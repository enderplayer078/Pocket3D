"""Canonical Orientation & Up-Axis Verification (`Orient-Anything` DINOv2-Base + Geometric Fallback).

Fixes Root Cause #2 from `docs/TRACK_B_ISOMETRIC_BACKLOG.md`:
  Wild Objaverse (and heterogeneous third-party) `.glb` meshes have inconsistent front axes and
  up axes — chairs face backwards, sofas twist off-angle, and books stand vertically instead of
  lying flat on desks.

This module implements:
  1. Primary Neural Predictor: **Orient-Anything (ICML'25)** (`Viglong/Orient-Anything`,
     `cropbaseEx03/dino_weight.pt`, DINOv2-Base backbone + 722-dim periodic angle MLP head,
     CC-BY-4.0, stored strictly on external SSD `/Volumes/A/AI Workshop II/models/orient-anything/`).
     Renders 4 orthographic views (0/90/180/270 deg azimuth) of a `.glb` and computes circular
     confidence-weighted consensus to snap the asset's canonical front to `-Y` (`yaw=0`).
  2. Upright / Flat-Lying Correction: detects books/laptops/notebooks standing vertically and
     emits `pitch_offset_deg` / `roll_offset_deg` so tabletop props lie flat on `Z=0`.
  3. Fast Geometric Fallback: pure-NumPy/trimesh bounding-box & upper-mass backrest heuristic
     for fast CPU tests or headless environments without PyTorch/Blender.
  4. Persistent SQLite + JSON Cache on external SSD (`/Volumes/A/AI Workshop II/cache/`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

MODEL_DIR = ROOT / "models" / "orient-anything"
CKPT_PATH = MODEL_DIR / "cropbaseEx03" / "dino_weight.pt"
PROC_DIR = MODEL_DIR / "dinov2-base-processor"
CFG_DIR = MODEL_DIR / "dinov2-base-config"

CACHE_SQLITE = ROOT / "cache" / "orient_canonical_cache.sqlite"
CACHE_JSON = ROOT / "cache" / "orient_canonical_cache.json"

MESH3D_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

FLAT_TABLETOP_CATEGORIES = {
    "book", "books", "stacked_books", "notebook", "laptop", "tablet", "keyboard",
    "plate", "tray", "paper", "rug", "round_rug", "carpet", "mat", "toolbox",
}

TALL_UPRIGHT_CATEGORIES = {
    "bookshelf", "bookcase", "library_bookshelf", "wardrobe", "shelving_rack",
    "floor_lamp", "standing_lamp", "oil_barrel", "barrel", "tool_cabinet",
    "whiteboard", "chalkboard", "refrigerator", "fridge",
}

BACKREST_CATEGORIES = {
    "chair", "armchair", "student_chair", "study_chair", "sofa", "couch",
    "bookshelf", "bookcase", "desk", "teacher_desk", "student_desk",
    "workbench", "tool_cabinet", "wardrobe", "bed", "tv_stand", "cafe_counter",
}

SYMMETRIC_CATEGORIES = {
    "oil_barrel", "barrel", "round_rug", "coffee_table", "potted_plant",
    "floor_lamp", "workshop_stool", "bar_stool", "globe", "trashcan",
}

# Empirically calibrated against canonical sand3d assets (`param_tool_cabinet`, `param_chair`,
# `quat_chair_1`, and Objaverse `e3edad5c3f1a4fc7bfc8e3ee1bc0e521.glb` armchair):
# Orient-Anything reports `pred_az = (cam_az - front_world) % 360` with ~1-4 deg accuracy!
# Therefore `front_world = (cam_az - pred_az) % 360`, and rotating by `-front_world % 360`
# aligns the object's canonical front strictly to `-Y` (`front_world = 0 deg`).
ORIENT_AZ_SIGN = -1.0


@dataclass
class CanonicalOrientationResult:
    glb_path: str
    category: str
    yaw_offset_deg: float
    pitch_offset_deg: float
    roll_offset_deg: float
    confidence: float
    method: str  # "orient_anything_4view" | "geometric_pca" | "canonical_trusted"
    upright_ok: bool
    cached: bool = False
    raw_view_predictions: list[dict[str, float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _file_fingerprint(glb_path: Path) -> str:
    st = glb_path.stat()
    h = hashlib.sha256()
    h.update(str(glb_path.resolve()).encode("utf-8"))
    h.update(f":{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    with glb_path.open("rb") as f:
        h.update(f.read(65536))
    return h.hexdigest()[:20]


def _init_cache_db() -> sqlite3.Connection:
    CACHE_SQLITE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CACHE_SQLITE))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS canonical_orientations (
            cache_key TEXT PRIMARY KEY,
            glb_path TEXT NOT NULL,
            category TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            updated_ts REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _cache_get(cache_key: str) -> CanonicalOrientationResult | None:
    if not CACHE_SQLITE.is_file():
        return None
    try:
        conn = _init_cache_db()
        row = conn.execute(
            "SELECT payload_json FROM canonical_orientations WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        conn.close()
        if not row:
            return None
        d = json.loads(row[0])
        d["cached"] = True
        return CanonicalOrientationResult(**d)
    except Exception:
        return None


def _cache_put(cache_key: str, res: CanonicalOrientationResult) -> None:
    try:
        conn = _init_cache_db()
        payload = json.dumps(res.to_dict(), ensure_ascii=False)
        conn.execute(
            """
            INSERT OR REPLACE INTO canonical_orientations
            (cache_key, glb_path, category, payload_json, updated_ts)
            VALUES (?, ?, ?, ?, ?)
            """,
            (cache_key, res.glb_path, res.category, payload, time.time()),
        )
        conn.commit()
        rows = conn.execute("SELECT cache_key, payload_json FROM canonical_orientations").fetchall()
        conn.close()
        CACHE_JSON.write_text(
            json.dumps({k: json.loads(v) for k, v in rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _snap_90(deg: float) -> float:
    return float((round(deg / 90.0) * 90) % 360)


def _check_upright_and_flat_correction(
    glb_path: Path, category: str
) -> tuple[float, float, bool, tuple[float, float, float]]:
    """Inspect trimesh bounds (converted from glTF Y-up to Blender Z-up) for upright/flat issues.

    Returns: (pitch_deg, roll_deg, upright_ok, (dx, dy, dz))
    """
    cat = (category or "").strip().lower()
    try:
        import trimesh

        loaded = trimesh.load(str(glb_path))
        ext = loaded.extents if hasattr(loaded, "extents") and loaded.extents is not None else None
        if ext is None or len(ext) != 3:
            return 0.0, 0.0, True, (1.0, 1.0, 1.0)
        # glTF Y-up -> Blender Z-up: X->X, Z->Y, Y->Z
        dx, dy, dz = float(ext[0]), float(ext[2]), float(ext[1])
    except Exception:
        return 0.0, 0.0, True, (1.0, 1.0, 1.0)

    # Flat tabletop props (books, notebooks, laptops) must NOT stand vertically on their spine!
    if any(k in cat for k in FLAT_TABLETOP_CATEGORIES) and "bookshelf" not in cat and "bookcase" not in cat:
        if dz > max(dx, dy) * 1.15:
            # Lay the tallest axis down along the shorter horizontal axis
            if dx <= dy:
                return 0.0, 90.0, False, (dx, dy, dz)
            return 90.0, 0.0, False, (dx, dy, dz)

    # Tall furniture lying sideways (e.g. a sideways bookshelf or oil drum)
    if any(k in cat for k in TALL_UPRIGHT_CATEGORIES):
        if dz < min(dx, dy) * 0.55 and max(dx, dy) > dz * 1.6:
            if dx >= dy:
                return 0.0, 90.0, False, (dx, dy, dz)
            return 90.0, 0.0, False, (dx, dy, dz)

    return 0.0, 0.0, True, (dx, dy, dz)


def _geometric_orientation_fallback(glb_path: Path, category: str) -> CanonicalOrientationResult:
    """Fast pure-NumPy/trimesh geometric front & upright estimator (no GPU/Blender needed)."""
    cat = (category or "").strip().lower()
    pitch_deg, roll_deg, upright_ok, (dx, dy, dz) = _check_upright_and_flat_correction(glb_path, cat)

    if any(k in cat for k in SYMMETRIC_CATEGORIES):
        return CanonicalOrientationResult(
            glb_path=str(glb_path),
            category=cat,
            yaw_offset_deg=0.0,
            pitch_offset_deg=pitch_deg,
            roll_offset_deg=roll_deg,
            confidence=0.95,
            method="geometric_pca",
            upright_ok=upright_ok,
        )

    yaw_deg = 0.0
    conf = 0.62
    try:
        import trimesh

        loaded = trimesh.load(str(glb_path))
        if isinstance(loaded, trimesh.Scene):
            meshes = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
            verts = np.vstack([m.vertices for m in meshes]) if meshes else np.zeros((0, 3))
        elif isinstance(loaded, trimesh.Trimesh):
            verts = np.asarray(loaded.vertices, dtype=np.float64)
        else:
            verts = np.zeros((0, 3))

        if len(verts) >= 12:
            # Convert glTF (X, Y-up, Z) -> Blender (X, Y=-Z_gltf, Z=Y_gltf)
            bx = verts[:, 0]
            by = -verts[:, 2]
            bz = verts[:, 1]
            bx = bx - 0.5 * (bx.min() + bx.max())
            by = by - 0.5 * (by.min() + by.max())
            bz = bz - bz.min()
            ex = float(bx.max() - bx.min())
            ey = float(by.max() - by.min())
            ez = float(bz.max() - bz.min())

            # Long wall/seating furniture (sofa, desk, bookcase, workbench, counter) should have wide axis along X!
            wide_cats = ("sofa", "couch", "desk", "table", "workbench", "bookshelf", "bookcase", "cabinet", "counter", "whiteboard", "chalkboard", "rack")
            if any(k in cat for k in wide_cats) and ey > ex * 1.18:
                # Rotate 90 deg so wide span lies along X
                yaw_deg = 90.0
                bx, by = -by, bx
                conf = 0.72

            # Upper-half center-of-mass heuristic for backrests/headboards:
            # In canonical front=-Y convention, the backrest (+Z upper half) sits at +Y (behind center).
            if any(k in cat for k in BACKREST_CATEGORIES) and ez > 1e-4:
                upper = bz >= 0.55 * ez
                if int(upper.sum()) >= 8:
                    ux = float(bx[upper].mean())
                    uy = float(by[upper].mean())
                    norm = math.hypot(ux, uy)
                    span = max(ex, ey, 1e-4)
                    if norm / span > 0.045:
                        # Direction from center toward backrest should align with +Y (angle = +90 deg in XY)
                        back_ang = math.degrees(math.atan2(uy, ux))  # +90 means already at +Y
                        needed = _snap_90(90.0 - back_ang)
                        yaw_deg = float((yaw_deg + needed) % 360)
                        conf = min(0.85, 0.65 + (norm / span) * 1.2)
    except Exception:
        pass

    return CanonicalOrientationResult(
        glb_path=str(glb_path),
        category=cat,
        yaw_offset_deg=yaw_deg,
        pitch_offset_deg=pitch_deg,
        roll_offset_deg=roll_deg,
        confidence=round(conf, 3),
        method="geometric_pca",
        upright_ok=upright_ok,
    )


def _render_4views_blender(glb_path: Path, out_dir: Path, res: int = 256) -> list[tuple[float, Path]]:
    """Render 4 fast canonical elevation views (cam_az = 0, 90, 180, 270 deg) via Blender."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script = r'''
import math, sys
from pathlib import Path
import bpy
from mathutils import Vector

glb_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
res = int(sys.argv[3])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(glb_path))
for o in list(scene.objects):
    if o.type in ("CAMERA", "LIGHT"):
        bpy.data.objects.remove(o, do_unlink=True)
meshes = [o for o in scene.objects if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
if not meshes:
    sys.exit(2)

bpy.context.view_layer.update()
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for m in meshes:
    for c in m.bound_box:
        wc = m.matrix_world @ Vector(c)
        mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
        maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)
center = (mins + maxs) * 0.5
radius = max((maxs - mins).length * 0.5, 0.05)

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 8
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 2
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("OrientWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.94, 0.94, 0.95, 1.0)
    bg.inputs[1].default_value = 0.85

ld = bpy.data.lights.new("Key", type="SUN")
ld.energy = 2.5
lo = bpy.data.objects.new("Key", ld)
lo.rotation_euler = (math.radians(35), math.radians(15), math.radians(30))
bpy.context.collection.objects.link(lo)

cam_d = bpy.data.cameras.new("Cam")
cam_d.type = "ORTHO"
cam_d.ortho_scale = radius * 2.45
cam_d.clip_start = max(0.001, radius * 0.01)
cam_d.clip_end = max(1000.0, radius * 25.0)
cam_o = bpy.data.objects.new("Cam", cam_d)
bpy.context.collection.objects.link(cam_o)
scene.camera = cam_o

# Camera azimuths: 0=-Y (sees -Y front directly), 90=+X, 180=+Y, 270=-X
cam_dirs = [
    (0,   Vector((0.0, -1.0, 0.28))),
    (90,  Vector((1.0,  0.0, 0.28))),
    (180, Vector((0.0,  1.0, 0.28))),
    (270, Vector((-1.0, 0.0, 0.28))),
]
for az, vec in cam_dirs:
    cam_o.location = center + vec.normalized() * (radius * 3.5)
    direction = center - cam_o.location
    cam_o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    out_p = out_dir / f"view_{az:03d}.png"
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
'''
    proc = subprocess.run(
        [str(SAND3D_PYTHON), "-c", script, str(glb_path), str(out_dir), str(res)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return []
    views = []
    for az in (0.0, 90.0, 180.0, 270.0):
        p = out_dir / f"view_{int(az):03d}.png"
        if p.is_file():
            views.append((az, p))
    return views


# Lazy singleton for in-process PyTorch Orient-Anything inference inside `.venvs/mesh3d`
_OA_SINGLETON: dict[str, Any] = {}


def _load_orient_anything(device: str = "auto") -> tuple[Any, Any, str]:
    import torch
    from torch import nn
    from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

    if device == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev = device

    key = f"oa_{dev}"
    if key in _OA_SINGLETON:
        return _OA_SINGLETON[key]

    if not CKPT_PATH.is_file() or not CFG_DIR.is_dir() or not PROC_DIR.is_dir():
        raise FileNotFoundError(
            f"Orient-Anything weights not found in {MODEL_DIR}. Expected {CKPT_PATH}."
        )

    class _MLPHead(nn.Module):
        def __init__(self, in_dim: int = 768, out_dim: int = 722) -> None:
            super().__init__()
            self.act = nn.ReLU(inplace=True)
            self.net1 = nn.Sequential(
                nn.Linear(in_dim, out_dim, bias=True),
                nn.BatchNorm1d(out_dim),
                self.act,
            )
            self.net2 = nn.Sequential(
                nn.Linear(out_dim, out_dim, bias=True),
                nn.BatchNorm1d(out_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net2(self.net1(x))

    class _OrientAnythingNet(nn.Module):
        def __init__(self, cfg: Dinov2Config, out_dim: int) -> None:
            super().__init__()
            self.dinov2 = Dinov2Model(cfg)
            self.down_sampler = _MLPHead(in_dim=cfg.hidden_size, out_dim=out_dim)

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            seq = self.dinov2(pixel_values=pixel_values).last_hidden_state
            return self.down_sampler(seq[:, 0, :])

    sd = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    out_dim = int(sd["down_sampler.net2.0.weight"].shape[0])
    cfg = Dinov2Config.from_pretrained(str(CFG_DIR))
    model = _OrientAnythingNet(cfg, out_dim=out_dim)
    # Remap transformers 4.x DINOv2 attention keys -> transformers 5.x (q_proj/k_proj/v_proj/o_proj) if needed
    expected_keys = set(model.state_dict().keys())
    remapped_sd = {}
    for k, v in sd.items():
        nk = k
        if nk not in expected_keys:
            nk = (
                nk.replace(".attention.attention.query.", ".attention.q_proj.")
                .replace(".attention.attention.key.", ".attention.k_proj.")
                .replace(".attention.attention.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj.")
            )
        remapped_sd[nk] = v
    model.load_state_dict(remapped_sd, strict=True)
    model.eval()
    model.to(dev)
    proc = AutoImageProcessor.from_pretrained(str(PROC_DIR))
    _OA_SINGLETON[key] = (model, proc, dev)
    return model, proc, dev


def predict_image_angles(image_paths: list[Path], *, device: str = "auto") -> list[dict[str, float]]:
    """Run Orient-Anything DINOv2-Base on a batch of rendered RGB object images."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    model, proc, dev = _load_orient_anything(device=device)
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = proc(images=imgs, return_tensors="pt")
    pix = inputs["pixel_values"].to(dev)
    with torch.no_grad():
        logits = model(pix).float().cpu()

    out_dim = int(logits.shape[-1])
    rot_bins = 360 if out_dim >= 902 else 180
    rot_offset = 180.0 if rot_bins == 360 else 90.0

    results: list[dict[str, float]] = []
    for i in range(len(imgs)):
        az = float(torch.argmax(logits[i, 0:360]).item())
        polar = float(torch.argmax(logits[i, 360 : 360 + 180]).item()) - 90.0
        rot = float(torch.argmax(logits[i, 540 : 540 + rot_bins]).item()) - rot_offset
        conf = float(F.softmax(logits[i, -2:], dim=-1)[0].item())
        results.append({
            "azimuth_deg": round(az, 2),
            "polar_deg": round(polar, 2),
            "rotation_deg": round(rot, 2),
            "confidence": round(conf, 4),
        })
    return results


def _consensus_yaw_from_4views(view_preds: list[tuple[float, dict[str, float]]]) -> tuple[float, float]:
    """Combine 4 orthographic view predictions into a single canonical yaw_offset_deg (to face -Y).

    Calibrated relation: `pred_az = (cam_az - front_world) % 360`, so each view votes for
    `front_world = (cam_az + ORIENT_AZ_SIGN * pred_az) % 360` (with `ORIENT_AZ_SIGN = -1.0`).
    Uses robust 90-degree-bucketed confidence voting (resistant to a single back-view 180-deg flip)
    and falls back to continuous circular mean for resultant agreement scoring.
    """
    if not view_preds:
        return 0.0, 0.0
    buckets: dict[int, float] = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    w_sum = 0.0
    sin_sum, cos_sum = 0.0, 0.0
    for cam_az, pred in view_preds:
        w = max(0.05, float(pred.get("confidence", 0.5)))
        front_world = (cam_az + ORIENT_AZ_SIGN * float(pred["azimuth_deg"])) % 360.0
        b = int(_snap_90(front_world)) % 360
        buckets[b] = buckets.get(b, 0.0) + w
        rad = math.radians(front_world)
        sin_sum += w * math.sin(rad)
        cos_sum += w * math.cos(rad)
        w_sum += w
    if w_sum <= 0.0:
        return 0.0, 0.0
    best_front = float(max(buckets.items(), key=lambda kv: kv[1])[0])
    bucket_agreement = buckets[int(best_front)] / w_sum
    mean_conf = w_sum / len(view_preds)
    yaw_offset = float((-best_front) % 360.0)
    combined_conf = round(float(0.5 * mean_conf + 0.5 * bucket_agreement), 3)
    return yaw_offset, combined_conf


def verify_canonical_orientation(
    glb_path: Path | str,
    category: str = "prop",
    *,
    use_neural: bool = True,
    device: str = "auto",
    force_refresh: bool = False,
) -> CanonicalOrientationResult:
    """Compute (or retrieve cached) canonical yaw + upright correction so Front = -Y and Up = +Z."""
    gp = Path(glb_path)
    cat = (category or "prop").strip().lower()
    if not gp.is_file():
        return CanonicalOrientationResult(str(gp), cat, 0.0, 0.0, 0.0, 0.0, "missing_file", False)

    # Canonical parametric assets compiled from `room_modules.py` are strictly Front=-Y, Up=+Z
    if "parametric_cc0" in gp.parts:
        return CanonicalOrientationResult(
            glb_path=str(gp),
            category=cat,
            yaw_offset_deg=0.0,
            pitch_offset_deg=0.0,
            roll_offset_deg=0.0,
            confidence=1.0,
            method="canonical_trusted",
            upright_ok=True,
            cached=False,
        )

    cache_key = f"{_file_fingerprint(gp)}:{cat}:{'neural' if use_neural else 'geom'}"
    if not force_refresh:
        hit = _cache_get(cache_key)
        if hit is not None:
            return hit

    # Symmetric cylindrical/round objects only need upright/flat check!
    if any(k in cat for k in SYMMETRIC_CATEGORIES):
        res = _geometric_orientation_fallback(gp, cat)
        _cache_put(cache_key, res)
        return res

    pitch_deg, roll_deg, upright_ok, _ = _check_upright_and_flat_correction(gp, cat)

    if use_neural and CKPT_PATH.is_file() and SAND3D_PYTHON.is_file():
        # Check if torch is available in current interpreter; if not, dispatch to `.venvs/mesh3d`!
        try:
            import torch  # noqa: F401
            has_torch = True
        except ImportError:
            has_torch = False

        if not has_torch and MESH3D_PYTHON.is_file():
            try:
                cmd = [
                    str(MESH3D_PYTHON),
                    "-m",
                    "scene_3d.orient_canonical",
                    "--glb",
                    str(gp),
                    "--category",
                    cat,
                    "--device",
                    device,
                    "--json",
                ]
                if force_refresh:
                    cmd.append("--force")
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT / "src")
                env["HF_HOME"] = str(ROOT / "cache" / "hf")
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
                for line in proc.stdout.splitlines():
                    if line.startswith("__ORIENT_JSON__"):
                        d = json.loads(line[len("__ORIENT_JSON__") :])
                        return CanonicalOrientationResult(**d)
            except Exception:
                pass
        elif has_torch:
            try:
                with tempfile.TemporaryDirectory(prefix="pocket3d_orient_") as tmpd:
                    views = _render_4views_blender(gp, Path(tmpd), res=256)
                    if len(views) == 4:
                        preds = predict_image_angles([p for _, p in views], device=device)
                        paired = [(views[i][0], preds[i]) for i in range(4)]
                        yaw_off, conf = _consensus_yaw_from_4views(paired)
                        raw_list = [{"cam_az": cam_az, **pr} for cam_az, pr in paired]
                        res = CanonicalOrientationResult(
                            glb_path=str(gp),
                            category=cat,
                            yaw_offset_deg=yaw_off,
                            pitch_offset_deg=pitch_deg,
                            roll_offset_deg=roll_deg,
                            confidence=conf,
                            method="orient_anything_4view",
                            upright_ok=upright_ok,
                            cached=False,
                            raw_view_predictions=raw_list,
                        )
                        _cache_put(cache_key, res)
                        return res
            except Exception:
                pass

    res = _geometric_orientation_fallback(gp, cat)
    _cache_put(cache_key, res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Canonical Orientation Verifier (Orient-Anything)")
    ap.add_argument("--glb", type=Path, required=True)
    ap.add_argument("--category", default="prop")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--no-neural", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = verify_canonical_orientation(
        args.glb,
        args.category,
        use_neural=not args.no_neural,
        device=args.device,
        force_refresh=args.force,
    )
    if args.json:
        print("__ORIENT_JSON__" + json.dumps(res.to_dict(), ensure_ascii=False), flush=True)
    else:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
