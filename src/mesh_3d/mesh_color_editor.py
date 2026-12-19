"""Pocket3D v9 — Instant Natural-Language 3D Mesh & Voxel Recolor Editor (< 0.5s, Zero OpenCV).

Pure NumPy + PIL + Trimesh implementation so it runs natively inside BOTH `.venvs/wepm-mlx`
(Live Studio & WePM-4B) AND `.venvs/mesh3d` with zero OpenCV dependency!

Works directly on ANY UV-textured `.glb` (from Hunyuan3D + UV v6.4) AND syncs its Direct Voxel `.glb`:
  1. Extracts dominant semantic color clusters (K=5..7) from the active UV texture in CIELAB space.
  2. Uses local `WePM-4B-MLX` (strong Thai + Vision) to map a natural Thai or English edit instruction
     (e.g. "เปลี่ยนสีตัวรถเวสป้าเป็นสีแดงสด เบาะสีดำ") onto exact cluster `from_hex -> to_hex` rules.
  3. Applies smooth Gaussian-weighted CIELAB chromaticity transfer (preserving 100% of original
     3D shading, highlights, AO creases, and anti-aliased seams!) onto the 1024px UV texture.
  4. Saves the edited Smooth `.glb` + automatically regenerates the synced `96^3` Direct Voxel `.glb`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import colorsys


def _perceptual_color_name(hx: str) -> tuple[str, str]:
    """Accurate HSV-based EN/TH perceptual color namer (never calls mint green 'silver'!)."""
    r, g, b = _hex_to_rgb(hx)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0

    # Achromatic (true grays / blacks / whites — dark rubber/tires with subtle bounce tint stay 'black'!)
    if v < 0.20 or (v < 0.27 and s < 0.32):
        return ("black", "ดำ")
    if s < 0.12:
        if v > 0.85:
            return ("white", "ขาว")
        if v > 0.62:
            return ("light gray", "เทาอ่อน")
        if v > 0.35:
            return ("gray", "เทา")
        return ("dark gray", "เทาเข้ม")

    # Chromatic hue bands
    if h_deg < 12 or h_deg >= 345:
        if s < 0.45 and v > 0.72:
            return ("pastel pink", "ชมพูอ่อน")
        if v < 0.45:
            return ("dark red", "แดงเข้ม")
        return ("red", "แดง")
    if h_deg < 28:
        if s < 0.50 and v > 0.72:
            return ("peach pink", "ชมพูพีช")
        if v < 0.55:
            return ("brown", "น้ำตาล")
        return ("orange-red", "ส้มแดง")
    if h_deg < 44:
        if v < 0.58:
            return ("brown", "น้ำตาล")
        if s < 0.45 and v > 0.75:
            return ("beige", "ครีมเบจ")
        return ("orange", "ส้ม")
    if h_deg < 66:
        if v < 0.52:
            return ("olive brown", "น้ำตาลอมเขียว")
        if s < 0.40 and v > 0.75:
            return ("cream", "ครีม")
        return ("yellow", "เหลือง")
    if h_deg < 145:
        if v < 0.42:
            return ("dark green", "เขียวเข้ม")
        if s < 0.45 and v > 0.65:
            return ("light green", "เขียวอ่อน")
        return ("green", "เขียว")
    if h_deg < 178:
        if v < 0.45:
            return ("dark mint green", "เขียวมิ้นต์เข้ม")
        if s < 0.55:
            return ("mint green", "เขียวมิ้นต์")
        return ("teal green", "เขียวอมฟ้า")
    if h_deg < 205:
        if v < 0.45:
            return ("dark teal", "ฟ้าอมเขียวเข้ม")
        return ("cyan", "ฟ้าอ่อน")
    if h_deg < 252:
        if v < 0.42:
            return ("navy blue", "น้ำเงินเข้ม")
        if s < 0.45 and v > 0.68:
            return ("sky blue", "ฟ้าอ่อน")
        return ("blue", "น้ำเงิน")
    if h_deg < 292:
        if v < 0.42:
            return ("dark purple", "ม่วงเข้ม")
        return ("purple", "ม่วง")
    if h_deg < 345:
        if v > 0.68:
            return ("pink", "ชมพู")
        return ("magenta", "ชมพูบานเย็น")
    return ("gray", "เทา")


# ---------------------------------------------------------------------------
# Vectorized Pure-NumPy sRGB <-> CIELAB (D65, L in [0..100], a,b in [-128..127])
# ---------------------------------------------------------------------------

def _srgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    A = 500.0 * (fx - fy)
    B = 200.0 * (fy - fz)
    return np.stack([L, A, B], axis=-1).astype(np.float32)


def _lab_to_srgb_u8(lab: np.ndarray) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = A / 500.0 + fy
    fz = fy - B / 200.0

    eps = 0.008856
    kappa = 903.3
    x = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa) * 1.00000
    z = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = str(hx).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (180, 180, 180)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def _load_glb_mesh_and_texture(glb_path: Path) -> tuple[trimesh.Trimesh, Image.Image]:
    loaded = trimesh.load(str(glb_path))
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not meshes:
            raise ValueError(f"No mesh in {glb_path}")
        mesh = meshes[0].copy() if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    else:
        mesh = loaded.copy()

    vis = getattr(mesh, "visual", None)
    mat = getattr(vis, "material", None)
    tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if tex is None:
        raise ValueError(f"Mesh {glb_path} has no UV baseColorTexture to edit")
    return mesh, tex.convert("RGB")


def _kmeans_lab(pts: np.ndarray, k: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(pts)
    k = min(max(2, int(k)), n)
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = pts[rng.integers(0, n)]
    d2 = np.sum((pts - centers[0]) ** 2, axis=1)
    for ci in range(1, k):
        probs = d2 / max(float(d2.sum()), 1e-8)
        centers[ci] = pts[rng.choice(n, p=probs)]
        d2 = np.minimum(d2, np.sum((pts - centers[ci]) ** 2, axis=1))
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(15):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        for ci in range(k):
            m = assign == ci
            if np.any(m):
                centers[ci] = pts[m].mean(axis=0)
    return assign, centers


def _load_multimesh_scene(glb_path: Path) -> tuple[trimesh.Scene | None, list[tuple[str, trimesh.Trimesh, Image.Image]]]:
    """Return (scene, [(name, geom, tex_pil), ...]) if glb_path is a TRUE Multi-Mesh UV scene (>=2 textured parts)."""
    loaded = trimesh.load(str(glb_path))
    if not isinstance(loaded, trimesh.Scene):
        return None, []
    parts: list[tuple[str, trimesh.Trimesh, Image.Image]] = []
    for gname, geom in loaded.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        mat = getattr(getattr(geom, "visual", None), "material", None)
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if tex is not None:
            parts.append((gname, geom, tex.convert("RGB")))
    if len(parts) >= 2:
        return loaded, parts
    return None, []


def extract_dominant_uv_clusters(glb_path: str | Path, n_clusters: int = 8, seed: int = 42) -> list[dict[str, Any]]:
    """Extract top K perceptual color regions from a UV-textured `.glb` (Multi-Mesh part-native or 1-Mesh k-means)."""
    p = Path(glb_path)
    scene, mm_parts = _load_multimesh_scene(p)
    if scene is not None and len(mm_parts) >= 2:
        total_faces = sum(len(g.faces) for _, g, _ in mm_parts)
        out_clusters: list[dict[str, Any]] = []
        for idx, (gname, geom, tex_pil) in enumerate(mm_parts):
            arr = np.asarray(tex_pil, dtype=np.uint8)
            H, W = arr.shape[:2]
            uv = getattr(geom.visual, "uv", None)
            if uv is not None and len(uv) > 0:
                c_uv = uv[geom.faces].mean(axis=1)
                u = np.mod(c_uv[:, 0], 1.0)
                v = np.mod(c_uv[:, 1], 1.0)
                px = np.clip((u * (W - 1)).astype(np.int32), 0, W - 1)
                py = np.clip(((1.0 - v) * (H - 1)).astype(np.int32), 0, H - 1)
                sample_rgb = arr[py, px]
            else:
                sample_rgb = arr.reshape(-1, 3)
            lab = _srgb_u8_to_lab(sample_rgb)
            med_lab = np.median(lab, axis=0).astype(np.float32)
            hx = _rgb_to_hex(_lab_to_srgb_u8(med_lab))
            en_name, th_name = _perceptual_color_name(hx)
            out_clusters.append({
                "id": f"part_{idx}",
                "part_name": gname,
                "hex": hx,
                "name_en": en_name,
                "name_th": th_name,
                "area_pct": round(100.0 * len(geom.faces) / max(total_faces, 1), 1),
                "faces": int(len(geom.faces)),
                "multimesh": True,
            })
        out_clusters.sort(key=lambda c: -float(c["area_pct"]))
        return out_clusters

    mesh, tex_pil = _load_glb_mesh_and_texture(p)
    arr = np.asarray(tex_pil, dtype=np.uint8)
    H, W = arr.shape[:2]

    uv = getattr(mesh.visual, "uv", None)
    if uv is not None and len(uv) > 0:
        u = np.mod(uv[:, 0], 1.0)
        v = np.mod(uv[:, 1], 1.0)
        px = np.clip((u * (W - 1)).astype(np.int32), 0, W - 1)
        py = np.clip(((1.0 - v) * (H - 1)).astype(np.int32), 0, H - 1)
        sample_rgb = arr[py, px]
    else:
        sample_rgb = arr.reshape(-1, 3)

    rng = np.random.default_rng(seed)
    if len(sample_rgb) > 20000:
        sample_rgb = sample_rgb[rng.choice(len(sample_rgb), size=20000, replace=False)]

    lab = _srgb_u8_to_lab(sample_rgb)
    labels, centers_lab = _kmeans_lab(lab, k=n_clusters, seed=seed)
    counts = np.bincount(labels, minlength=len(centers_lab))
    total = float(max(counts.sum(), 1))

    raw_clusters = []
    for ci in np.argsort(-counts):
        frac = float(counts[ci]) / total
        if frac < 0.008:
            continue
        c_lab = centers_lab[ci]
        c_rgb = _lab_to_srgb_u8(c_lab)
        merged = False
        for existing in raw_clusters:
            if float(np.linalg.norm(c_lab - existing["_lab"])) < 10.5:
                existing["area_pct"] = round(existing["area_pct"] + frac * 100.0, 1)
                merged = True
                break
        if not merged:
            hx = _rgb_to_hex(c_rgb)
            en_name, th_name = _perceptual_color_name(hx)
            raw_clusters.append({
                "id": f"col_{len(raw_clusters)}",
                "hex": hx,
                "name_en": en_name,
                "name_th": th_name,
                "area_pct": round(frac * 100.0, 1),
                "_lab": c_lab,
            })

    for c in raw_clusters:
        c.pop("_lab", None)
    return raw_clusters


def recolor_uv_texture_lab(
    tex_pil: Image.Image,
    edits: list[dict[str, str]],
    *,
    sigma_ab: float = 18.0,
    sigma_l: float = 24.0,
    untouched_hexes: list[str] | None = None,
) -> Image.Image:
    """Apply smooth shading-preserving CIELAB color swaps on a 1024px UV texture (~0.18s pure NumPy!).

    Uses chroma-adaptive bandwidth + untouched-cluster repulsion (F16 fix) so editing dark muted colors
    never spills onto nearby chrome, black tires, or contrasting seats.
    """
    arr_rgb = np.asarray(tex_pil.convert("RGB"), dtype=np.uint8)
    lab = _srgb_u8_to_lab(arr_rgb)  # L in [0..100], a,b in [-128..127]

    valid_edits = []
    for e in edits:
        f_hx = str(e.get("from_hex") or "").strip()
        t_hx = str(e.get("to_hex") or "").strip()
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", f_hx) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", t_hx):
            continue
        if f_hx.upper() == t_hx.upper():
            continue
        f_lab = _srgb_u8_to_lab(np.array(_hex_to_rgb(f_hx), dtype=np.uint8))
        t_lab = _srgb_u8_to_lab(np.array(_hex_to_rgb(t_hx), dtype=np.uint8))
        valid_edits.append((f_lab, t_lab))

    if not valid_edits:
        return tex_pil.copy()

    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Precompute min squared LAB distance to any explicitly untouched cluster (protects chrome/tires/ears!)
    untouched_min_d2 = None
    if untouched_hexes:
        for uh in untouched_hexes:
            if not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(uh).strip()):
                continue
            u_lab = _srgb_u8_to_lab(np.array(_hex_to_rgb(uh), dtype=np.uint8))
            ud2 = ((L - u_lab[0]) / 18.0) ** 2 + ((A - u_lab[1]) / 12.0) ** 2 + ((B - u_lab[2]) / 12.0) ** 2
            untouched_min_d2 = ud2 if untouched_min_d2 is None else np.minimum(untouched_min_d2, ud2)

    w_sum = np.zeros_like(L)
    dL_acc = np.zeros_like(L)
    dA_acc = np.zeros_like(A)
    dB_acc = np.zeros_like(B)

    for f_lab, t_lab in valid_edits:
        f_chroma = math.hypot(float(f_lab[1]), float(f_lab[2]))
        # Tighten chroma bandwidth for low-chroma / dark muted shades so they never spill onto neutral chrome/black!
        sig_l = 14.0 if f_chroma < 12.0 else (18.0 if f_chroma < 24.0 else sigma_l)
        sig_ab = 9.0 if f_chroma < 12.0 else (12.0 if f_chroma < 24.0 else sigma_ab)
        dist2 = ((L - f_lab[0]) / sig_l) ** 2 + ((A - f_lab[1]) / sig_ab) ** 2 + ((B - f_lab[2]) / sig_ab) ** 2
        w = np.exp(-0.5 * dist2)
        if untouched_min_d2 is not None:
            # Smooth competitive gate: suppress weight wherever pixel is closer to an untouched cluster
            w = w * (1.0 / (1.0 + np.exp(3.0 * (dist2 - untouched_min_d2))))
        w = np.where(w >= 0.20, np.clip((w - 0.20) / 0.80, 0.0, 1.0), 0.0)

        # Preserve local 3D shading contrast while shifting overall lightness & chroma cleanly
        delta_L = (t_lab[0] - f_lab[0]) * 0.80
        delta_A = t_lab[1] - f_lab[1]
        delta_B = t_lab[2] - f_lab[2]

        w_sum += w
        dL_acc += w * delta_L
        dA_acc += w * delta_A
        dB_acc += w * delta_B

    mask = w_sum > 1e-4
    denom = np.maximum(w_sum, 1.0)
    out_lab = np.empty_like(lab)
    out_lab[:, :, 0] = np.clip(L + np.where(mask, dL_acc / denom, 0.0), 0.0, 100.0)
    out_lab[:, :, 1] = np.clip(A + np.where(mask, dA_acc / denom, 0.0), -128.0, 127.0)
    out_lab[:, :, 2] = np.clip(B + np.where(mask, dB_acc / denom, 0.0), -128.0, 127.0)

    return Image.fromarray(_lab_to_srgb_u8(out_lab), mode="RGB")


DEFAULT_RECOLOR_MODEL = (
    ROOT / "models" / "WePM-4B-v9-WiSE45-MLX"
    if (ROOT / "models" / "WePM-4B-v9-WiSE45-MLX").is_dir()
    else ROOT / "models" / "WePocketModel1.0-4B-MLX"
)


def plan_recolor_edits_with_vlm(
    instruction: str,
    clusters: list[dict[str, Any]],
    *,
    ref_image_path: str | Path | None = None,
    model_dir: Path = DEFAULT_RECOLOR_MODEL,
) -> tuple[list[dict[str, str]], float]:
    """Use local WePM-4B-v9-WiSE45-MLX (E11 98.1% Cluster F1, 2.0% Leakage!) to map Thai/EN recolor requests."""
    from local_vlm.wepm_client import PocketVLM
    from src.e11_architect.prompts import build_task_b_prompt

    prompt = build_task_b_prompt(instruction, clusters)
    imgs = [Path(ref_image_path)] if (ref_image_path and Path(ref_image_path).is_file()) else None
    with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
        res = vlm.generate(prompt, images=imgs, max_new_tokens=260, temperature=0.0)
        peak = vlm.peak_memory_gib()
    raw = (res.get("text") or "").strip()
    m = re.search(r"\[.*\]", raw, flags=re.S)
    edits: list[dict[str, str]] = []
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list):
                valid_froms = {c["hex"].upper() for c in clusters}
                cluster_labs = {c["hex"].upper(): _srgb_u8_to_lab(np.array(_hex_to_rgb(c["hex"]), dtype=np.uint8)) for c in clusters}
                seen_from = set()
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    fh = str(item.get("from_hex", "")).strip().upper()
                    th = str(item.get("to_hex", "")).strip().upper()
                    if not re.fullmatch(r"#[0-9A-F]{6}", fh) or not re.fullmatch(r"#[0-9A-F]{6}", th):
                        continue
                    if fh not in valid_froms:
                        # Snap slightly drifted hex to nearest palette cluster if deltaE < 12
                        f_lab = _srgb_u8_to_lab(np.array(_hex_to_rgb(fh), dtype=np.uint8))
                        best_c, best_d = None, 999.0
                        for chx, clab in cluster_labs.items():
                            d = float(np.linalg.norm(f_lab - clab))
                            if d < best_d:
                                best_c, best_d = chx, d
                        if best_c and best_d < 12.0:
                            fh = best_c
                        else:
                            continue
                    if fh in seen_from:
                        continue
                    seen_from.add(fh)
                    edits.append({
                        "from_hex": fh,
                        "to_hex": th,
                        "part": str(item.get("part") or "region"),
                    })
        except Exception:
            pass
    return edits, peak


def apply_recolor_to_glb(
    in_glb: str | Path,
    out_glb: str | Path,
    edits: list[dict[str, str]],
    *,
    out_voxel_glb: str | Path | None = None,
    voxel_res: int = 96,
    all_clusters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Recolor a UV-textured `.glb` (E12 Part-Exact for Multi-Mesh `.glb`s, CIELAB Gaussian for legacy 1-mesh) + sync Voxel."""
    t0 = time.monotonic()
    in_p = Path(in_glb)
    out_p = Path(out_glb)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # E12 Multi-Mesh Part-Exact Recolor Path (0.000% cross-part spillover, solves F16!)
    scene, mm_parts = _load_multimesh_scene(in_p)
    if scene is not None and len(mm_parts) >= 2:
        from src.mesh_3d.part_segmenter import _recolor_part_texture_exact, _sample_face_lab

        part_meds: list[tuple[str, trimesh.Trimesh, Image.Image, np.ndarray, str]] = []
        for gname, geom, tex_pil in mm_parts:
            flab = _sample_face_lab(geom, tex_pil)
            mlab = np.median(flab, axis=0).astype(np.float32)
            part_meds.append((gname, geom, tex_pil, mlab, _rgb_to_hex(_lab_to_srgb_u8(mlab)).upper()))

        edited_parts: list[str] = []
        for e in edits:
            fh = str(e.get("from_hex") or "").strip().upper()
            th = str(e.get("to_hex") or "").strip().upper()
            part_hint = str(e.get("part_name") or "").strip()
            if not re.fullmatch(r"#[0-9A-F]{6}", th):
                continue
            if fh == th and not part_hint:
                continue
            f_lab = _srgb_u8_to_lab(np.array(_hex_to_rgb(fh), dtype=np.uint8)) if re.fullmatch(r"#[0-9A-F]{6}", fh) else None

            matched = []
            for item in part_meds:
                gname, geom, tex_pil, mlab, phx = item
                if part_hint and (part_hint == gname or part_hint in gname):
                    matched.append(item)
                elif f_lab is not None and (phx == fh or float(np.linalg.norm(mlab - f_lab)) < 14.0):
                    # Protect deep black tires (L<22) unless user explicitly targeted a dark cluster (L<26)
                    if float(mlab[0]) < 22.0 and float(f_lab[0]) >= 26.0:
                        continue
                    matched.append(item)
            if not matched and f_lab is not None:
                # Fallback to single nearest sub-mesh if deltaE < 22
                best = min(part_meds, key=lambda it: float(np.linalg.norm(it[3] - f_lab)))
                if float(np.linalg.norm(best[3] - f_lab)) < 22.0:
                    matched = [best]

            for gname, geom, tex_pil, mlab, _ in matched:
                if gname in edited_parts:
                    continue
                new_tex = _recolor_part_texture_exact(tex_pil, mlab, th)
                mat = geom.visual.material
                if hasattr(mat, "baseColorTexture") and mat.baseColorTexture is not None:
                    mat.baseColorTexture = new_tex
                elif hasattr(mat, "image"):
                    mat.image = new_tex
                edited_parts.append(gname)

        scene.export(str(out_p))
        mesh_dt = round(time.monotonic() - t0, 3)

        vox_stats = {}
        if out_voxel_glb is not None:
            from src.voxel_3d.mesh_to_voxel import glb_to_voxel_canvas

            canvas, vstats = glb_to_voxel_canvas(out_p, res=voxel_res, n_colors=48)
            vmesh, mstats = canvas.to_culled_greedy_trimesh(scale_m=0.35)
            vp = Path(out_voxel_glb)
            vp.parent.mkdir(parents=True, exist_ok=True)
            vmesh.export(str(vp))
            vox_stats = {**vstats, **mstats}

        return {
            "ok": True,
            "mode": "multimesh_part_exact_e12",
            "mesh_count": len(mm_parts),
            "edited_parts": edited_parts,
            "in_glb": str(in_glb),
            "out_glb": str(out_p),
            "out_voxel_glb": str(out_voxel_glb) if out_voxel_glb else None,
            "edits": edits,
            "mesh_recolor_seconds": mesh_dt,
            "total_seconds": round(time.monotonic() - t0, 3),
            "voxel_stats": vox_stats,
        }

    # Legacy 1-Mesh CIELAB Gaussian Recolor Path
    mesh, tex_pil = _load_glb_mesh_and_texture(in_p)
    edited_froms = {str(e.get("from_hex", "")).strip().upper() for e in edits}
    clusters = all_clusters if all_clusters is not None else extract_dominant_uv_clusters(in_glb)
    untouched = [c["hex"].upper() for c in clusters if c["hex"].upper() not in edited_froms]
    new_tex = recolor_uv_texture_lab(tex_pil, edits, untouched_hexes=untouched)

    mat = mesh.visual.material
    if hasattr(mat, "baseColorTexture") and mat.baseColorTexture is not None:
        mat.baseColorTexture = new_tex
    elif hasattr(mat, "image"):
        mat.image = new_tex

    mesh.export(str(out_p))
    mesh_dt = round(time.monotonic() - t0, 3)

    vox_stats = {}
    if out_voxel_glb is not None:
        from src.voxel_3d.mesh_to_voxel import glb_to_voxel_canvas

        canvas, vstats = glb_to_voxel_canvas(out_p, res=voxel_res, n_colors=48)
        vmesh, mstats = canvas.to_culled_greedy_trimesh(scale_m=0.35)
        vp = Path(out_voxel_glb)
        vp.parent.mkdir(parents=True, exist_ok=True)
        vmesh.export(str(vp))
        vox_stats = {**vstats, **mstats}

    return {
        "ok": True,
        "in_glb": str(in_glb),
        "out_glb": str(out_p),
        "out_voxel_glb": str(out_voxel_glb) if out_voxel_glb else None,
        "edits": edits,
        "mesh_recolor_seconds": mesh_dt,
        "total_seconds": round(time.monotonic() - t0, 3),
        "voxel_stats": vox_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-glb", required=True)
    ap.add_argument("--out-glb", required=True)
    ap.add_argument("--out-voxel-glb", default="")
    ap.add_argument("--instruction", default="", help="Natural Thai/English recolor instruction (planned by WePM-4B)")
    ap.add_argument("--ref-image", default="", help="Optional reference image to help WePM-4B identify parts")
    ap.add_argument("--edits-json", default="", help="Direct JSON list of [{from_hex, to_hex}] edits (skips VLM)")
    ap.add_argument("--voxel-res", type=int, default=96)
    args = ap.parse_args()

    clusters = extract_dominant_uv_clusters(args.in_glb)
    if args.edits_json:
        edits = json.loads(args.edits_json)
        vlm_peak = 0.0
    elif args.instruction:
        edits, vlm_peak = plan_recolor_edits_with_vlm(
            args.instruction, clusters, ref_image_path=args.ref_image or None
        )
    else:
        print(json.dumps({"clusters": clusters}, indent=2, ensure_ascii=False))
        return

    res = apply_recolor_to_glb(
        args.in_glb,
        args.out_glb,
        edits,
        out_voxel_glb=args.out_voxel_glb or None,
        voxel_res=args.voxel_res,
    )
    res["clusters"] = clusters
    res["vlm_peak_gib"] = vlm_peak
    print("__MESH_RECOLOR__" + json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
