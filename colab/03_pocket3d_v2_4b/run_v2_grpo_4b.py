"""Phase 6 (Pocket3D v2): WePM-1.0-4B + Curated Multi-Part SFT (1,600 items across 4 Sandflow datasets)
+ On-Policy Visual-Grounded GRPO v2 (Live In-Process Blender Render + Frozen WePM Mode E Visual Sim + Anti-Proxy Multi-Part Reward).

Runs cleanly on Colab Pro NVIDIA A100 (40 GB) or NVIDIA L4 (23.7 GB). Rejects T4 (no native BF16).
Supports `--smoke-test` (2-3 min pre-flight validation of 4B VRAM, Blender render fallback, Mode E/J, and 1 GRPO step).

Outputs -> /content/pocket3d_phase6_out/
"""
from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT_DIR = Path("/content/pocket3d_phase6_out")
DATA_CACHE = Path("/content/pocket3d_phase6_data")
MODEL_DIR = Path("/content/WePocketModel1.0-4B")
REPO_DIR = Path("/content/WePocketModel")
OOD_POKEBALL_PATH = Path("/content/ood_pokeball.png")
DRIVE_SYNC_DIR = Path("/content/drive/MyDrive/Pocket3D_Phase6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)


def _drive_available() -> bool:
    return Path("/content/drive/MyDrive").is_dir()


def _sync_file_to_drive(local_file: Path, dst_name: str | None = None) -> None:
    if not _drive_available() or not local_file.is_file():
        return
    DRIVE_SYNC_DIR.mkdir(parents=True, exist_ok=True)
    dst = DRIVE_SYNC_DIR / (dst_name or local_file.name)
    tmp = DRIVE_SYNC_DIR / f".tmp_{dst.name}"
    shutil.copy2(local_file, tmp)
    tmp.replace(dst)
    print(f"  [DRIVE SYNC OK] {dst.name} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)


def _pack_bf16_adapter_to_drive(src_dir: Path, zip_stem: str) -> None:
    if not _drive_available() or not (src_dir / "adapter_model.safetensors").is_file():
        return
    from safetensors.torch import load_file, save_file

    stage_root = Path("/content/p6_bf16_stage")
    tmp_dir = stage_root / zip_stem
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name == "adapter_model.safetensors":
            sd = load_file(str(f))
            save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(tmp_dir / f.name))
        elif f.is_file():
            shutil.copy2(f, tmp_dir / f.name)
    zp = stage_root / f"{zip_stem}.zip"
    zp.unlink(missing_ok=True)
    subprocess.run(["zip", "-rq", str(zp), zip_stem], cwd=str(stage_root), check=True)
    _sync_file_to_drive(zp)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    zp.unlink(missing_ok=True)


def _sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def bootstrap() -> None:
    # Check spec WITHOUT importing peft/transformers first (avoids split-brain transformers after pip upgrade!)
    missing = [pkg for pkg in ("peft", "sand3d", "trimesh", "datasets") if importlib.util.find_spec(pkg) is None]
    if missing:
        _sh(
            "pip install -q --upgrade transformers peft accelerate "
            "datasets trimesh sand3d==1.7.0 'Pillow==12.3.0' pillow-heif"
        )
    if not REPO_DIR.exists():
        _sh(f"git clone --depth 1 https://github.com/Tencent/WePocketModel.git {REPO_DIR}")
    # Ensure runtime.py dtype safety patch
    rp = REPO_DIR / "inference" / "runtime.py"
    rs = rp.read_text(encoding="utf-8")
    if "features.to(self.dtype)" in rs:
        rs = rs.replace(
            "embeddings[0, mask, :] = features.to(self.dtype)",
            "embeddings[0, mask, :] = features.to(embeddings.dtype)",
        )
        rs = rs.replace(
            "embeddings[:, -1, :] = self.slots[slot_role]",
            "embeddings[:, -1, :] = self.slots[slot_role].to(embeddings.dtype)",
        )
        rp.write_text(rs, encoding="utf-8")
    if not (MODEL_DIR / "config.json").exists():
        from huggingface_hub import snapshot_download

        print("Downloading tencent/WePocketModel1.0-4B...", flush=True)
        snapshot_download("tencent/WePocketModel1.0-4B", local_dir=str(MODEL_DIR))


bootstrap()

sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "inference"))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, message=".*Kwargs passed to.*")

import numpy as np
import torch
import torch.nn.functional as F
import transformers
transformers.utils.logging.set_verbosity_error()
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from runtime import UniModelTransformers

# ---------------------------------------------------------------------------
# 1. Exact Matched Eval Splits (SimReady-10 + CAD-10 + MultiPart-OOD-6)
# ---------------------------------------------------------------------------
PHASE1_SIMREADY_VAL_IDS = [
    "simready-testingTool_multimeter_c01",
    "simready-decor_candle_d01",
    "simready-decor_candle_h01",
    "simready-consumable_lubricant_grease_white_lithium_a01",
    "simready-food_beverage_beerBottle_h01",
    "simready-tool_hammer_a03",
    "simready-suspension_strut_assembly_b01",
    "simready-kitchenware_spatula_i02",
    "simready-kitchenware_spoon_k01",
    "simready-kitchenware_spatula_h01",
]

PROMPT_TEMPLATE = (
    "Write a concise, executable `sand3d` Python program (`import sand3d as s3d`) "
    "to accurately model the {family} shown in the image, including its distinct parts and material colors. "
    "Keep functions short (at most 8 parameters each), compose separate sub-parts in `s3d.assembly(...)` "
    "when the object has multiple components, and define a zero-argument entry function. "
    "Output ONLY a single ```python ... ``` code block."
)

SOLID_OPS = {"box", "cylinder", "sphere", "cone", "torus", "revolve", "loft", "sweep", "extrude", "pipe", "capsule"}
BANNED_IMPORTS = {"os", "sys", "subprocess", "shutil", "socket", "http", "urllib", "requests", "pathlib", "ctypes"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "input"}

# ---------------------------------------------------------------------------
# 2. Isolated Verifier + In-Process 2-View Studio Renderer (3-Tier Fallback)
# ---------------------------------------------------------------------------
VERIFIER_RUNNER_V3 = r'''
import inspect, json, math, os, sys
from pathlib import Path
import numpy as np
import sand3d as s3d
import trimesh
from PIL import Image

code_path = Path(sys.argv[1])
glb_path = Path(sys.argv[2])
render_path = Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
entry_hint = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None

s3d.empty_scene()
ns = {"__name__": "__sand3d_candidate__"}
exec(compile(code_path.read_text(encoding="utf-8"), str(code_path), "exec"), ns)

fn = ns.get(entry_hint) if (entry_hint and callable(ns.get(entry_hint))) else None
if fn is None:
    for name, obj in ns.items():
        if name.startswith("_") or not inspect.isfunction(obj):
            continue
        if getattr(obj, "__module__", None) not in (None, "__sand3d_candidate__"):
            continue
        sig = inspect.signature(obj)
        req = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not req:
            fn, entry_hint = obj, name
            break
if fn is not None:
    root = fn()
    if root is None:
        raise RuntimeError("Entry returned None")
else:
    # Top-level sand3d scripts (e.g., Sandflow/sand3d-cad) create meshes directly in Blender scene
    import bpy
    roots = [o for o in bpy.context.scene.objects if o.parent is None and o.type in ("MESH", "EMPTY")]
    if not roots:
        raise RuntimeError("No zero-arg entry function and no top-level scene meshes")
    root = roots[0] if len(roots) == 1 else s3d.assembly("scene_root", *roots)
    entry_hint = "__top_level__"

s3d.export(root, str(glb_path))
if not glb_path.is_file() or glb_path.stat().st_size == 0:
    raise RuntimeError("Empty GLB")

loaded = trimesh.load(str(glb_path))
if isinstance(loaded, trimesh.Scene):
    geoms = list(loaded.geometry.values())
    mesh_count = len(geoms)
    verts = sum(len(g.vertices) for g in geoms if hasattr(g, "vertices"))
    faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
    bounds = loaded.bounds
else:
    mesh_count, verts, faces, bounds = 1, len(loaded.vertices), len(loaded.faces), loaded.bounds

if bounds is None or not np.all(np.isfinite(bounds)):
    raise RuntimeError("Invalid bounds")
ext = (bounds[1] - bounds[0]).tolist()
vol = float(ext[0] * ext[1] * ext[2])

render_ok = False
render_engine = "NONE"

def _render_blender_2view(glb_p: Path, out_p: Path) -> str:
    import bpy, mathutils
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("No meshes after GLB import")

    mins = mathutils.Vector((1e9, 1e9, 1e9))
    maxs = mathutils.Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for c in obj.bound_box:
            w = obj.matrix_world @ mathutils.Vector(c)
            for i in range(3):
                mins[i] = min(mins[i], w[i])
                maxs[i] = max(maxs[i], w[i])
    center = (mins + maxs) * 0.5
    radius = max((maxs - mins).length * 0.5, 1e-3)

    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("W")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.86, 0.86, 0.86, 1.0)
        bg.inputs[1].default_value = 0.85
    scene.world.color = (0.86, 0.86, 0.86)
    scene.render.resolution_x = 256
    scene.render.resolution_y = 256
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Add simple studio key+fill lights for CYCLES fallback
    l1 = bpy.data.lights.new("Key", type="SUN")
    l1.energy = 2.6
    lo1 = bpy.data.objects.new("Key", l1)
    lo1.rotation_euler = (math.radians(45), math.radians(15), math.radians(35))
    scene.collection.objects.link(lo1)

    dist = radius * 3.05
    views = [
        ("iso", center + mathutils.Vector((dist * 0.72, -dist * 0.72, dist * 0.52))),
        ("front", center + mathutils.Vector((0.0, -dist * 1.05, dist * 0.08))),
    ]
    tmp_dir = out_p.parent

    # On headless Linux (Colab without DISPLAY), go straight to CYCLES CPU (never touches OpenGL/X11 -> zero segfault risk!).
    # On macOS or desktop Linux with display, prefer WORKBENCH first (~0.2s) with CYCLES fallback.
    headless_linux = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    engine_order = ("CYCLES",) if headless_linux else ("BLENDER_WORKBENCH", "CYCLES")
    used = None
    for eng in engine_order:
        try:
            scene.render.engine = eng
            if eng == "BLENDER_WORKBENCH":
                scene.display.shading.light = "STUDIO"
                scene.display.shading.color_type = "MATERIAL"
                scene.display.shading.show_specular_highlight = True
                scene.display.shading.show_cavity = True
            else:
                scene.cycles.device = "CPU"
                scene.cycles.samples = 6
                scene.cycles.use_denoising = False
                scene.cycles.max_bounces = 2
                scene.cycles.diffuse_bounces = 1
                scene.cycles.glossy_bounces = 1
            imgs = []
            tmp_files = []
            for vname, pos in views:
                cam.location = pos
                cam.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
                vp = tmp_dir / f"_{out_p.stem}_{vname}.png"
                tmp_files.append(vp)
                scene.render.filepath = str(vp)
                bpy.ops.render.render(write_still=True)
                imgs.append(Image.open(vp).convert("RGB"))
            sheet = Image.new("RGB", (512, 256), (220, 220, 220))
            sheet.paste(imgs[0], (0, 0))
            sheet.paste(imgs[1], (256, 0))
            sheet.save(out_p)
            for vp in tmp_files:
                vp.unlink(missing_ok=True)
            used = eng
            break
        except Exception:
            continue
    if not used:
        raise RuntimeError("Both WORKBENCH and CYCLES failed")
    return used

def _render_trimesh_fallback(scene_obj, out_p: Path) -> str:
    # Ultra-fast software Z-buffered point/face projection fallback (never requires OpenGL)
    mesh = scene_obj.dump(concatenate=True) if isinstance(scene_obj, trimesh.Scene) else scene_obj
    pts = np.asarray(mesh.vertices, dtype=np.float32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    center = (pts.min(axis=0) + pts.max(axis=0)) * 0.5
    pts = pts - center
    scale = max(float(np.abs(pts).max()), 1e-4)
    pts = pts / scale

    def proj(rot_y_deg: float, rot_x_deg: float) -> Image.Image:
        ry, rx = math.radians(rot_y_deg), math.radians(rot_x_deg)
        cy, sy = math.cos(ry), math.sin(ry)
        cx, sx = math.cos(rx), math.sin(rx)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
        R = Rx @ Ry
        p = pts @ R.T
        n = norms @ R.T
        light = np.array([0.4, 0.7, 0.6], dtype=np.float32)
        light /= np.linalg.norm(light)
        shade = np.clip((n @ light) * 0.55 + 0.45, 0.15, 0.95)
        canvas = np.full((256, 256, 3), 222, dtype=np.uint8)
        zbuf = np.full((256, 256), -1e9, dtype=np.float32)
        xs = np.clip(((p[:, 0] * 0.40 + 0.5) * 255).astype(np.int32), 1, 254)
        ys = np.clip(((-p[:, 1] * 0.40 + 0.5) * 255).astype(np.int32), 1, 254)
        order = np.argsort(p[:, 2])
        for idx in order:
            x, y, z = xs[idx], ys[idx], p[idx, 2]
            if z > zbuf[y, x]:
                zbuf[y, x] = z
                val = int(shade[idx] * 175)
                canvas[y - 1 : y + 2, x - 1 : x + 2] = (val, val, val)
        return Image.fromarray(canvas)

    sheet = Image.new("RGB", (512, 256), (222, 222, 222))
    sheet.paste(proj(38, 22), (0, 0))
    sheet.paste(proj(0, 6), (256, 0))
    sheet.save(out_p)
    return "SOFTWARE_PIL"

if render_path is not None and faces >= 24 and vol > 0:
    try:
        render_engine = _render_blender_2view(glb_path, render_path)
        render_ok = render_path.is_file()
    except Exception:
        try:
            render_engine = _render_trimesh_fallback(loaded, render_path)
            render_ok = render_path.is_file()
        except Exception:
            render_ok = False

print("__VJSON__" + json.dumps({
    "entry": entry_hint,
    "mesh_count": int(mesh_count),
    "verts": int(verts),
    "faces": int(faces),
    "extents": [round(float(x), 4) for x in ext],
    "vol": round(vol, 6),
    "render_ok": bool(render_ok),
    "render_engine": render_engine,
}))
'''


def extract_code_and_fence(text: str) -> tuple[str, bool]:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip(), True
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip(), False
    return text.strip(), False


def count_ast_parts(code: str) -> tuple[int, int, int]:
    """Return (assembly_args, solid_op_calls, max_fn_params)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0, 0, 99
    asm_args = 0
    solid_calls = 0
    max_params = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            max_params = max(max_params, len(node.args.args))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in ("s3d", "sand3d"):
                    if node.func.attr == "assembly":
                        # First arg is assembly name, remaining args are parts
                        asm_args = max(asm_args, max(0, len(node.args) - 1))
                    elif node.func.attr in SOLID_OPS:
                        solid_calls += 1
    return asm_args, solid_calls, max_params


def aspect_similarity(ext_a: list[float], ext_b: list[float]) -> float:
    a = sorted([max(float(x), 1e-6) for x in ext_a])
    b = sorted([max(float(x), 1e-6) for x in ext_b])
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return round(sum(x * y for x, y in zip(a, b)) / (na * nb + 1e-12), 4)


def cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return round(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)), 4)


def verify_sand3d_geometry_and_render(
    raw_text: str,
    *,
    save_glb: Path | None = None,
    save_render: Path | None = None,
    gt_extents: list[float] | None = None,
    gt_mesh_count: int = 1,
    entry_hint: str | None = None,
    timeout: int = 22,
) -> dict:
    """Runs AST gate + isolated sand3d execution + in-process 2-view render.
    Visual similarity (r5_visual) is added on GPU right after by `score_visual_reward_v3()`.
    """
    code, closed_fence = extract_code_and_fence(raw_text)
    res = {
        "reward": 0.0,
        "r1_fence": 0.06 if closed_fence else 0.0,
        "r2_ast": 0.0,
        "r3_build": 0.0,
        "r4_multipart": 0.0,
        "r5_visual": 0.0,
        "r6_aspect": 0.0,
        "syntax_ok": False,
        "build_ok": False,
        "proxy_collapse_flag": False,
        "error": None,
        "s3d_ops": 0,
        "solid_op_calls": 0,
        "max_fn_params": 0,
        "faces": 0,
        "mesh_count": 0,
        "extents": [],
        "aspect_sim": None,
        "visual_sim_256d": None,
        "render_ok": False,
        "render_engine": "NONE",
        "render_path": None,
    }
    if not code:
        res["error"] = "Empty code"
        return res
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        res["error"] = f"SyntaxError: {e.msg}"
        res["reward"] = round(res["r1_fence"] * 0.5, 4)
        return res

    imports_s3d, has_def = False, False
    ops = set()
    solid_ops_used = set()
    solid_calls = 0
    max_params = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                rm = a.name.split(".")[0]
                if rm in BANNED_IMPORTS:
                    res["error"] = f"Banned import: {rm}"
                    return res
                if rm == "sand3d":
                    imports_s3d = True
        elif isinstance(node, ast.ImportFrom):
            rm = (node.module or "").split(".")[0]
            if rm in BANNED_IMPORTS:
                res["error"] = f"Banned import: {rm}"
                return res
            if rm == "sand3d":
                imports_s3d = True
        elif isinstance(node, ast.FunctionDef):
            has_def = True
            max_params = max(max_params, len(node.args.args))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                res["error"] = f"Banned call: {node.func.id}"
                return res
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ("s3d", "sand3d"):
                ops.add(node.func.attr)
                if node.func.attr in SOLID_OPS:
                    solid_ops_used.add(node.func.attr)
                    solid_calls += 1

    res["s3d_ops"] = len(ops)
    res["solid_op_calls"] = solid_calls
    res["max_fn_params"] = max_params
    if not imports_s3d or (not has_def and solid_calls < 1):
        res["error"] = "Missing import sand3d or callable/solid ops"
        res["reward"] = round(res["r1_fence"] * 0.5, 4)
        return res

    res["syntax_ok"] = True
    res["r2_ast"] = 0.08 if max_params <= 10 else 0.04

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cf, rf = tdp / "cand.py", tdp / "run.py"
        cf.write_text(code, encoding="utf-8")
        rf.write_text(VERIFIER_RUNNER_V3, encoding="utf-8")
        gp = Path(save_glb) if save_glb else (tdp / "out.glb")
        gp.parent.mkdir(parents=True, exist_ok=True)
        rp = Path(save_render) if save_render else (tdp / "render_2view.png")
        rp.parent.mkdir(parents=True, exist_ok=True)

        try:
            proc = subprocess.run(
                [sys.executable, str(rf), str(cf), str(gp), str(rp), entry_hint or ""],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            res["error"] = f"Timeout > {timeout}s"
            res["reward"] = round(res["r1_fence"] + res["r2_ast"], 4)
            return res

        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("__VJSON__"):
                payload = json.loads(line[len("__VJSON__"):])
                break
        if proc.returncode != 0 or payload is None:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-2:]
            res["error"] = " | ".join(tail) if tail else f"Exit {proc.returncode}"
            res["reward"] = round(res["r1_fence"] + res["r2_ast"], 4)
            return res

        res["mesh_count"] = payload["mesh_count"]
        res["faces"] = payload["faces"]
        res["extents"] = payload["extents"]
        res["render_ok"] = payload["render_ok"]
        res["render_engine"] = payload["render_engine"]

        min_e = min(res["extents"]) if res["extents"] else 0.0
        max_e = max(res["extents"]) if res["extents"] else 0.0
        non_degen = (res["faces"] >= 24) and (payload["vol"] > 0) and (min_e > 1e-4) and (max_e / max(min_e, 1e-6) < 120.0)

        if non_degen:
            res["build_ok"] = True
            res["r3_build"] = 0.22

            # R4 (0.16): Anti-Single-Loft Structural Fidelity
            if gt_mesh_count >= 2:
                if res["mesh_count"] >= 2:
                    res["r4_multipart"] = 0.16
                elif solid_calls >= 2:
                    res["r4_multipart"] = 0.09
                else:
                    # Single-mesh single-loft collapse on a multi-part target!
                    res["r4_multipart"] = 0.02
                    res["proxy_collapse_flag"] = True
            else:
                res["r4_multipart"] = 0.16 if res["faces"] >= 48 else 0.10

            # R6 (0.10): Bounding-box aspect alignment
            if gt_extents and len(gt_extents) == 3:
                sim = aspect_similarity(res["extents"], gt_extents)
                res["aspect_sim"] = sim
                res["r6_aspect"] = round(0.10 * max(0.0, (sim - 0.50) / 0.50), 4)
            else:
                res["r6_aspect"] = 0.06

            if save_render and rp.is_file():
                res["render_path"] = str(rp)

    res["reward"] = round(
        res["r1_fence"] + res["r2_ast"] + res["r3_build"] + res["r4_multipart"] + res["r6_aspect"],
        4,
    )
    return res


def classify_err(err: str | None) -> str:
    if not err:
        return "pass"
    e = err.lower()
    if any(k in e for k in ("syntaxerror", "empty code", "missing import")):
        return "syntax_or_format"
    if "has no attribute" in e:
        return "hallucinated_s3d_api"
    if any(k in e for k in ("unexpected keyword", "positional argument", "typeerror")):
        return "wrong_api_args"
    if "nameerror" in e:
        return "undefined_name"
    if "timeout" in e:
        return "timeout"
    return "other_runtime"


# ---------------------------------------------------------------------------
# 3. Frozen Mode E & Mode J Helpers on GPU (Using WePM-4B Native Heads!)
# ---------------------------------------------------------------------------
def load_wepm_4b_bf16() -> UniModelTransformers:
    rt = UniModelTransformers(MODEL_DIR, device="cuda")
    rt.model.to(dtype=torch.bfloat16)
    rt.mgvb.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    rt.dtype = torch.bfloat16
    rt.slots = {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in rt.slots.items()}
    rt.head = rt.head.to(device="cuda", dtype=torch.bfloat16)
    rt.decision_head = rt.decision_head.to(device="cuda", dtype=torch.bfloat16)
    rt.model.requires_grad_(False)
    rt.model.model.visual.eval()
    return rt


@torch.no_grad()
def embed_image_256d(rt: UniModelTransformers, peft_model: PeftModel | None, img_path: str | Path) -> list[float]:
    """Compute invariant 256-d MRL visual embedding using the FROZEN base WePM-4B Mode E."""
    content = [{"type": "image", "path": Path(img_path)}]
    if peft_model is not None:
        with peft_model.disable_adapter():
            out = rt.embed(content, dims=[256])
    else:
        out = rt.embed(content, dims=[256])
    return out["embeddings"]["256"]


@torch.no_grad()
def evaluate_jev_critic(rt: UniModelTransformers, peft_model: PeftModel | None, render_path: str | Path, family: str) -> dict:
    """Evaluate 2-view render using frozen WePM-4B Mode J (JEV Decision Head)."""
    req = {
        "state": f"2-view 3D CAD render check. Target object category: {family}.",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Does the rendered 3D model accurately match the target object's recognizable silhouette and distinct parts?",
                "criteria": {
                    "accurate_multipart": "Matches target silhouette closely and includes essential distinct parts.",
                    "simplified_proxy": "Valid smooth mesh, but missing key parts or collapsed into a generic single blob/loft.",
                    "broken_mismatch": "Broken geometry, degenerate, or unrelated shape.",
                },
            }
        },
    }
    if peft_model is not None:
        with peft_model.disable_adapter():
            dec = rt.decide(req, images=[Path(render_path)])
    else:
        dec = rt.decide(req, images=[Path(render_path)])
    probs = dec["answers"]["q"]["probabilities"]
    return {
        "p_accurate": round(float(probs.get("accurate_multipart", 0.0)), 4),
        "p_proxy": round(float(probs.get("simplified_proxy", 0.0)), 4),
        "p_broken": round(float(probs.get("broken_mismatch", 0.0)), 4),
    }


def apply_visual_reward_v3(ver: dict, rt: UniModelTransformers, peft_model: PeftModel | None, gt_emb_256d: list[float] | None) -> dict:
    """Adds R5 Visual-Semantic Fidelity (0.38 max) from frozen WePM-4B Mode E 256-d cosine similarity."""
    if not ver.get("syntax_ok"):
        return ver
    if ver["build_ok"] and ver.get("render_path") and Path(ver["render_path"]).is_file() and gt_emb_256d is not None:
        try:
            cand_emb = embed_image_256d(rt, peft_model, ver["render_path"])
            vsim = cosine_sim(cand_emb, gt_emb_256d)
            ver["visual_sim_256d"] = vsim
            # Map visual sim [0.52, 0.88] -> [0.00, 0.38]
            ver["r5_visual"] = round(0.38 * max(0.0, min(1.0, (vsim - 0.52) / 0.36)), 4)
        except Exception as e:
            ver["r5_visual"] = 0.0
            ver["visual_error"] = str(e)[:120]
    ver["reward"] = round(
        ver["r1_fence"] + ver["r2_ast"] + ver["r3_build"] + ver["r4_multipart"] + ver["r5_visual"] + ver["r6_aspect"],
        4,
    )
    return ver


# ---------------------------------------------------------------------------
# 4. Multi-Dataset Curated Multi-Part Dataset Builder (4 Sandflow Datasets)
# ---------------------------------------------------------------------------
def is_clean_program(code: str, *, max_chars: int = 1550, max_lines: int = 52, require_multipart: bool = False) -> bool:
    if not code or len(code) > max_chars or code.count("\n") > max_lines:
        return False
    asm_args, solid_calls, max_p = count_ast_parts(code)
    if max_p > 8:
        return False
    if require_multipart and (asm_args < 2 and solid_calls < 2):
        return False
    return True


def prepare_datasets_v2(
    rt: UniModelTransformers,
    *,
    n_sft_sim: int = 500,
    n_sft_art: int = 450,
    n_sft_obj: int = 500,
    n_sft_cad: int = 150,
    n_rl_pool: int = 60,
    smoke: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    suffix = "_smoke" if smoke else ""
    sft_p = DATA_CACHE / f"sft_v2{suffix}.json"
    rl_p = DATA_CACHE / f"rl_v2{suffix}.json"
    val_p = DATA_CACHE / f"val_v2{suffix}.json"
    img_dir = DATA_CACHE / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if sft_p.exists() and rl_p.exists() and val_p.exists():
        print("Loaded cached Phase 6 datasets.", flush=True)
        return json.loads(sft_p.read_text()), json.loads(rl_p.read_text()), json.loads(val_p.read_text())

    if smoke:
        n_sft_sim, n_sft_art, n_sft_obj, n_sft_cad, n_rl_pool = 4, 2, 2, 0, 4

    def save_rec(row: dict, source: str) -> dict | None:
        img = row.get("render")
        if img is None:
            return None
        rid = str(row["id"])
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", rid)
        ip = img_dir / f"{safe_id}.png"
        if not ip.exists():
            img.convert("RGB").save(ip)
        prog = (row.get("program") or "").strip()
        asm_args, solid_calls, _ = count_ast_parts(prog)
        raw_fam = str(row.get("family") or "").strip().replace("_", " ")
        if not raw_fam or raw_fam.isdigit():
            raw_fam = "mechanical CAD part" if "cad" in source else "3D object"
        return {
            "id": rid,
            "safe_id": safe_id,
            "source": source,
            "family": raw_fam,
            "entry": row.get("entry"),
            "image_path": str(ip),
            "program": prog,
            "ast_parts": max(asm_args, solid_calls),
            "f_score": float(row.get("f_score") or 0.0),
        }

    val_rows: list[dict] = []
    if not smoke:
        # 1. Exact Phase 1 SimReady-10
        print("[Data 1/6] Loading exact Phase 1 SimReady-10 val...", flush=True)
        target_set = set(PHASE1_SIMREADY_VAL_IDS)
        found = {}
        for row in load_dataset("Sandflow/sand3d-simready", split="validation", streaming=True):
            if row["id"] in target_set:
                rec = save_rec(row, "simready_val")
                if rec:
                    found[row["id"]] = rec
            if len(found) == len(target_set):
                break
        for rid in PHASE1_SIMREADY_VAL_IDS:
            if rid in found:
                val_rows.append(found[rid])

        # 2. Exact CAD-10 val
        print("[Data 2/6] Loading 10 held-out CAD val...", flush=True)
        got_cad = 0
        for row in load_dataset("Sandflow/sand3d-cad", split="validation", streaming=True):
            if (row.get("f_score") or 0) < 0.85 or len(row.get("program") or "") > 1800:
                continue
            rec = save_rec(row, "cad_val")
            if rec:
                val_rows.append(rec)
                got_cad += 1
            if got_cad >= 10:
                break

        # 3. MultiPart-OOD-6 (3 articraft val + 2 objaverse val + user's Pokeball!)
        print("[Data 3/6] Loading MultiPart-OOD-6 val (articraft + objaverse + Pokeball)...", flush=True)
        got_art_v = 0
        for row in load_dataset("Sandflow/sand3d-articraft", split="validation", streaming=True):
            if (row.get("f_score") or 0) < 0.80 or not is_clean_program(row.get("program") or "", max_chars=1750, require_multipart=True):
                continue
            rec = save_rec(row, "ood_val")
            if rec:
                val_rows.append(rec)
                got_art_v += 1
            if got_art_v >= 3:
                break
        got_obj_v = 0
        for row in load_dataset("Sandflow/sand3d-objaverse", split="validation", streaming=True):
            if (row.get("f_score") or 0) < 0.80 or not is_clean_program(row.get("program") or "", max_chars=1750, require_multipart=True):
                continue
            rec = save_rec(row, "ood_val")
            if rec:
                val_rows.append(rec)
                got_obj_v += 1
            if got_obj_v >= 2:
                break
        if OOD_POKEBALL_PATH.is_file():
            dst_poke = img_dir / "ood_pokeball.png"
            shutil.copy2(OOD_POKEBALL_PATH, dst_poke)
            val_rows.append({
                "id": "ood-user_pokeball_a01",
                "safe_id": "ood-user_pokeball_a01",
                "source": "ood_val",
                "family": "spherical pokeball with red top hemisphere, white bottom hemisphere, dark center band, and round front button",
                "entry": None,
                "image_path": str(dst_poke),
                "program": "",
                "ast_parts": 4,
                "f_score": 1.0,
                "gt_extents": [0.1, 0.1, 0.1],
                "gt_mesh_count": 4,
            })
    else:
        for row in load_dataset("Sandflow/sand3d-simready", split="validation", streaming=True):
            rec = save_rec(row, "simready_val")
            if rec:
                val_rows.append(rec)
            if len(val_rows) >= 2:
                break

    sft_rows: list[dict] = []
    rl_rows: list[dict] = []

    def harvest(ds_name: str, src_tag: str, n_sft: int, n_rl: int, f_min: float, req_mp_ratio: float):
        print(f"[Harvest] {ds_name} -> target SFT={n_sft}, RL={n_rl} (multi-part priority, f>={f_min})...", flush=True)
        total_need = n_sft + n_rl
        mp_target = int(total_need * req_mp_ratio)
        got_mp, got_sp = 0, 0
        bucket: list[dict] = []
        seen_ids: set[str] = set()
        scanned = 0
        max_scan = max(total_need * 28, 10000)

        for attempt in range(3):
            try:
                ds_iter = load_dataset(ds_name, split="train", streaming=True)
                for row in ds_iter:
                    scanned += 1
                    if len(bucket) >= total_need or scanned > max_scan:
                        break
                    rid = str(row.get("id", ""))
                    if rid in seen_ids:
                        continue
                    prog = row.get("program") or ""
                    if (row.get("f_score") or 0) < f_min or not is_clean_program(prog, max_chars=1550, max_lines=52):
                        continue
                    asm_a, sol_c, _ = count_ast_parts(prog)
                    is_mp = (asm_a >= 2 or sol_c >= 2)
                    if is_mp:
                        if got_mp < mp_target or len(bucket) < total_need:
                            rec = save_rec(row, src_tag)
                            if rec:
                                seen_ids.add(rid)
                                bucket.append(rec)
                                got_mp += 1
                    else:
                        if got_sp < (total_need - mp_target):
                            rec = save_rec(row, src_tag)
                            if rec:
                                seen_ids.add(rid)
                                bucket.append(rec)
                                got_sp += 1
                    if len(bucket) > 0 and len(bucket) % 500 == 0:
                        print(f"    ... {ds_name}: {len(bucket)}/{total_need} collected (scanned={scanned})", flush=True)
                break
            except Exception as exc:
                print(f"  [WARN] Stream interrupted on {ds_name} (attempt {attempt+1}/3, collected={len(bucket)}): {exc}", flush=True)
                time.sleep(3)
        random.Random(42).shuffle(bucket)
        # Put multi-part items preferentially into RL pool so RL optimizes multi-part visual fidelity!
        mp_items = [r for r in bucket if r["ast_parts"] >= 2]
        sp_items = [r for r in bucket if r["ast_parts"] < 2]
        rl_take = mp_items[:n_rl]
        rem = mp_items[n_rl:] + sp_items
        if len(rl_take) < n_rl:
            need = n_rl - len(rl_take)
            rl_take.extend(rem[:need])
            rem = rem[need:]
        sft_rows.extend(rem[:n_sft])
        rl_rows.extend(rl_take)
        print(f"  -> collected SFT={min(len(rem), n_sft)}, RL={len(rl_take)} (multi-part={got_mp}/{len(bucket)}, scanned={scanned})", flush=True)

    rl_sim = 2 if smoke else int(n_rl_pool * 0.45)
    rl_art = 1 if smoke else int(n_rl_pool * 0.25)
    rl_obj = 1 if smoke else (n_rl_pool - rl_sim - rl_art)

    harvest("Sandflow/sand3d-simready", "simready_train", n_sft_sim, rl_sim, 0.80, 0.65)
    harvest("Sandflow/sand3d-articraft", "articraft_train", n_sft_art, rl_art, 0.80, 0.90)
    harvest("Sandflow/sand3d-objaverse", "objaverse_train", n_sft_obj, rl_obj, 0.80, 0.85)
    if n_sft_cad > 0:
        harvest("Sandflow/sand3d-cad", "cad_train", n_sft_cad, 0, 0.85, 0.70)

    # Pre-compute GT extents + GT mesh_count in parallel for RL pool & Val rows
    print(f"Pre-computing GT geometry (extents & mesh_count) for {len(rl_rows)} RL + {len(val_rows)} Val items...", flush=True)
    def _gt_geom(rec: dict):
        if not rec.get("program"):
            return rec
        v = verify_sand3d_geometry_and_render(
            f"```python\n{rec['program']}\n```",
            entry_hint=rec.get("entry"),
            timeout=16,
        )
        if v["build_ok"]:
            rec["gt_extents"] = v["extents"]
            rec["gt_mesh_count"] = max(int(v["mesh_count"]), 1)
        else:
            rec["gt_extents"] = None
            rec["gt_mesh_count"] = max(int(rec.get("ast_parts", 1)), 1)
        return rec

    with ThreadPoolExecutor(max_workers=4) as ex:
        rl_rows = list(ex.map(_gt_geom, rl_rows))
        val_rows = list(ex.map(_gt_geom, val_rows))
    rl_rows = [r for r in rl_rows if r.get("gt_extents") is not None]

    # Pre-compute frozen base WePM-4B Mode E 256-d target embeddings on GPU!
    print(f"Caching frozen WePM-4B 256-d target visual embeddings ({len(rl_rows) + len(val_rows)} images)...", flush=True)
    for rec in rl_rows + val_rows:
        rec["gt_emb_256d"] = embed_image_256d(rt, None, rec["image_path"])

    random.Random(42).shuffle(sft_rows)
    random.Random(42).shuffle(rl_rows)
    sft_p.write_text(json.dumps(sft_rows, ensure_ascii=False))
    rl_p.write_text(json.dumps(rl_rows, ensure_ascii=False))
    val_p.write_text(json.dumps(val_rows, ensure_ascii=False))
    mp_sft = sum(1 for r in sft_rows if r["ast_parts"] >= 2)
    mp_rl = sum(1 for r in rl_rows if r.get("gt_mesh_count", 1) >= 2)
    print(f"Datasets ready: SFT={len(sft_rows)} (multi-part={mp_sft}), RL={len(rl_rows)} (multi-mesh={mp_rl}), Val={len(val_rows)}", flush=True)
    return sft_rows, rl_rows, val_rows


def export_local_rag_index(rt: UniModelTransformers, sft_rows: list[dict]) -> dict:
    """Build a 40x-larger Local 3D Asset RAG index (up to 5,000 curated A+ multi-part items across 4 datasets)
    on G4/A100 GPU using exact frozen base WePM-4B Mode E (256-d MRL) + compact 128x128 JPEG thumbnails.
    """
    from PIL import Image

    rag_dir = OUT_DIR / "rag_5000"
    thumbs_dir = rag_dir / "thumbs"
    npz_path = rag_dir / "rag_5000_wepm4b.npz"
    meta_path = rag_dir / "rag_5000_meta.json"
    if npz_path.exists() and meta_path.exists():
        print(f"Local RAG-5000 index already exists ({npz_path.stat().st_size} bytes) — skipping rebuild.", flush=True)
        return {"rag_size": len(json.loads(meta_path.read_text())), "skipped": True}

    rag_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ BONUS STAGE: Building Local 3D Asset RAG ({len(sft_rows)} curated A+ items on GPU) ================", flush=True)
    t0 = time.monotonic()
    embs: list[list[float]] = []
    meta: list[dict] = []

    for i, rec in enumerate(sft_rows, 1):
        img_p = Path(rec["image_path"])
        if not img_p.is_file():
            continue
        try:
            vec = embed_image_256d(rt, None, img_p)
            thumb_name = f"{rec['safe_id']}.jpg"
            thumb_p = thumbs_dir / thumb_name
            if not thumb_p.exists():
                with Image.open(img_p) as im:
                    im.convert("RGB").thumbnail((128, 128))
                    im.convert("RGB").save(thumb_p, format="JPEG", quality=75, optimize=True)
            embs.append(vec)
            meta.append({
                "id": rec["id"],
                "safe_id": rec["safe_id"],
                "source": rec["source"],
                "family": rec["family"],
                "ast_parts": rec["ast_parts"],
                "f_score": rec["f_score"],
                "thumb": f"thumbs/{thumb_name}",
                "program": rec["program"],
            })
        except Exception:
            continue
        if i % 500 == 0 or i == len(sft_rows):
            print(f"  [RAG-5000] embedded {len(embs)}/{len(sft_rows)} items ({time.monotonic()-t0:.1f}s)", flush=True)

    mat = np.asarray(embs, dtype=np.float32)
    if mat.ndim == 2 and mat.shape[0] > 0:
        mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        np.savez_compressed(npz_path, emb_256=mat)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    elapsed = round(time.monotonic() - t0, 1)
    print(f"  [RAG-5000 DONE] {len(meta)} assets -> {npz_path.stat().st_size/1e6:.2f} MB .npz in {elapsed}s!", flush=True)
    if _drive_available():
        rag_zip = Path("/content/p6_rag_5000_bundle.zip")
        rag_zip.unlink(missing_ok=True)
        subprocess.run(["zip", "-rq", str(rag_zip), "rag_5000"], cwd=str(OUT_DIR), check=True)
        _sync_file_to_drive(rag_zip)
        rag_zip.unlink(missing_ok=True)
    return {"rag_size": len(meta), "seconds": elapsed, "npz_bytes": npz_path.stat().st_size if npz_path.exists() else 0}


# ---------------------------------------------------------------------------
# 5. SFT Loss, GRPO Log-Probs & Clean Nucleus Sampler
# ---------------------------------------------------------------------------
def prepare_prompt_tensors(rt: UniModelTransformers, row: dict):
    prompt = PROMPT_TEMPLATE.format(family=row["family"])
    content = [{"type": "image", "path": Path(row["image_path"])}, {"type": "text", "text": prompt}]
    with torch.no_grad():
        ids, emb, pos, _ = rt._prepare_inputs(content, task="generate")
    return ids, emb.to(dtype=torch.bfloat16), pos


def sft_loss(rt: UniModelTransformers, row: dict, max_length: int = 1536) -> torch.Tensor | None:
    ids, emb, pos = prepare_prompt_tensors(rt, row)
    tok = rt.processor.tokenizer
    ans = tok.encode(f"```python\n{row['program']}\n```", add_special_tokens=False)
    eos = rt.config.get("eos_token_id") or tok.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    if not ans or ans[-1] != eos:
        ans.append(eos)
    if len(ans) > 540 or len(ans) + ids.shape[1] > max_length:
        return None
    tgt = torch.tensor([ans], device="cuda")
    ans_emb = rt.model.get_input_embeddings()(tgt).to(dtype=torch.bfloat16)
    start = int(pos[1:].max()) + 1
    cont = torch.arange(len(ans), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
    cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(ans), device="cuda")
    full_emb = torch.cat((emb, ans_emb), dim=1).detach().requires_grad_(True)
    full_pos = torch.cat((pos, cont), dim=-1)
    hidden = rt.model.model.language_model(
        inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = rt.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


def sequence_token_logprobs(rt: UniModelTransformers, ids, emb, pos, token_ids: list[int], requires_grad: bool) -> torch.Tensor:
    tgt = torch.tensor([token_ids], device="cuda", dtype=torch.long)
    ans_emb = rt.model.get_input_embeddings()(tgt).to(dtype=torch.bfloat16)
    start = int(pos[1:].max()) + 1
    cont = torch.arange(len(token_ids), device="cuda").view(1, 1, -1).expand(4, 1, -1).clone() + start
    cont[0] = torch.arange(ids.shape[1], ids.shape[1] + len(token_ids), device="cuda")
    full_emb = torch.cat((emb, ans_emb), dim=1).detach()
    if requires_grad:
        full_emb.requires_grad_(True)
    full_pos = torch.cat((pos, cont), dim=-1)
    hidden = rt.model.model.language_model(
        inputs_embeds=full_emb, position_ids=full_pos, use_cache=False, return_dict=True
    ).last_hidden_state
    logits = rt.model.lm_head(hidden[:, ids.shape[1] - 1 : -1]).float()
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).squeeze(0)


def _sample_id_1d(logits_1d: torch.Tensor, temperature: float, top_p: float) -> int:
    clean = torch.nan_to_num(logits_1d.float(), nan=-1e9, posinf=1e4, neginf=-1e9)
    if temperature <= 1e-4:
        return int(clean.argmax().item())
    scaled = clean / temperature
    top_v, top_i = torch.topk(scaled, k=64)
    probs = F.softmax(top_v, dim=-1).clamp(min=0.0)
    cdf = torch.cumsum(probs, dim=-1)
    cutoff = cdf > top_p
    cutoff[1:] = cutoff[:-1].clone()
    cutoff[0] = False
    probs[cutoff] = 0.0
    total_p = probs.sum()
    if not torch.isfinite(total_p) or total_p <= 0:
        return int(top_i[0].item())
    probs = probs / total_p
    return int(top_i[torch.multinomial(probs, 1)].item())


@torch.no_grad()
def sample_completion(
    rt: UniModelTransformers,
    ids,
    emb,
    pos,
    *,
    max_new_tokens: int = 640,
    temperature: float = 0.2,
    top_p: float = 0.95,
) -> tuple[list[int], str, float]:
    t0 = time.monotonic()
    tok = rt.processor.tokenizer
    stop_ids = rt._stop_token_ids()
    out = rt.model.model.language_model(
        inputs_embeds=emb, position_ids=pos, use_cache=True, return_dict=True
    )
    past_kv = out.past_key_values
    cur_pos_0 = ids.shape[1]
    cur_mrope = int(pos[1:].max()) + 1
    generated: list[int] = []

    next_id = _sample_id_1d(rt.model.lm_head(out.last_hidden_state[:, -1])[0], temperature, top_p)
    for step_i in range(max_new_tokens):
        if next_id in stop_ids:
            generated.append(next_id)
            break
        generated.append(next_id)
        if step_i >= 20 and step_i % 6 == 0:
            dec = tok.decode(generated, skip_special_tokens=True)
            if dec.count("```") >= 2:
                break
        tok_t = torch.tensor([[next_id]], device="cuda")
        tok_emb = rt.model.get_input_embeddings()(tok_t).to(dtype=torch.bfloat16)
        step_pos = torch.full((4, 1, 1), cur_mrope, device="cuda", dtype=torch.long)
        step_pos[0] = cur_pos_0
        out = rt.model.model.language_model(
            inputs_embeds=tok_emb, position_ids=step_pos, past_key_values=past_kv, use_cache=True, return_dict=True
        )
        past_kv = out.past_key_values
        next_id = _sample_id_1d(rt.model.lm_head(out.last_hidden_state[:, -1])[0], temperature, top_p)
        cur_pos_0 += 1
        cur_mrope += 1

    text = tok.decode(generated, skip_special_tokens=True)
    return generated, text, round(time.monotonic() - t0, 2)


@torch.no_grad()
def sample_completions_batch(
    rt: UniModelTransformers,
    ids,
    emb,
    pos,
    *,
    group_size: int = 4,
    max_new_tokens: int = 560,
    temperature: float = 0.78,
    top_p: float = 0.95,
) -> tuple[list[tuple[list[int], str]], float]:
    """Generate all G GRPO rollouts in parallel in a single batched GPU forward pass (~3.3x faster)."""
    t0 = time.monotonic()
    tok = rt.processor.tokenizer
    stop_ids = rt._stop_token_ids()
    eos_pad = next(iter(stop_ids))

    try:
        emb_b = emb.expand(group_size, -1, -1).contiguous()
        pos_b = pos.expand(4, group_size, -1).contiguous()
        out = rt.model.model.language_model(
            inputs_embeds=emb_b, position_ids=pos_b, use_cache=True, return_dict=True
        )
        past_kv = out.past_key_values
        cur_pos_0 = ids.shape[1]
        cur_mrope = int(pos[1:].max()) + 1

        logits_b = rt.model.lm_head(out.last_hidden_state[:, -1])
        next_ids = [_sample_id_1d(logits_b[bi], temperature, top_p) for bi in range(group_size)]
        gens: list[list[int]] = [[] for _ in range(group_size)]
        done = [False] * group_size

        for step_i in range(max_new_tokens):
            for bi in range(group_size):
                if done[bi]:
                    continue
                nid = next_ids[bi]
                gens[bi].append(nid)
                if nid in stop_ids:
                    done[bi] = True
                elif step_i >= 20 and step_i % 6 == 0:
                    if tok.decode(gens[bi], skip_special_tokens=True).count("```") >= 2:
                        done[bi] = True
            if all(done):
                break
            feed = [eos_pad if done[bi] else next_ids[bi] for bi in range(group_size)]
            tok_t = torch.tensor(feed, device="cuda", dtype=torch.long).unsqueeze(1)
            tok_emb = rt.model.get_input_embeddings()(tok_t).to(dtype=torch.bfloat16)
            step_pos = torch.full((4, group_size, 1), cur_mrope, device="cuda", dtype=torch.long)
            step_pos[0] = cur_pos_0
            out = rt.model.model.language_model(
                inputs_embeds=tok_emb, position_ids=step_pos, past_key_values=past_kv, use_cache=True, return_dict=True
            )
            past_kv = out.past_key_values
            logits_b = rt.model.lm_head(out.last_hidden_state[:, -1])
            next_ids = [
                eos_pad if done[bi] else _sample_id_1d(logits_b[bi], temperature, top_p)
                for bi in range(group_size)
            ]
            cur_pos_0 += 1
            cur_mrope += 1

        del past_kv, out, emb_b, pos_b
        results = []
        for bi in range(group_size):
            tids = gens[bi] if gens[bi] else [eos_pad]
            results.append((tids, tok.decode(tids, skip_special_tokens=True)))
        return results, round(time.monotonic() - t0, 2)
    except Exception as e:
        print(f"  [WARN] Batched G={group_size} rollout fallback to serial ({type(e).__name__}: {e})", flush=True)
        torch.cuda.empty_cache()
        results = []
        for _ in range(group_size):
            tids, txt, _ = sample_completion(
                rt, ids, emb, pos, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
            )
            results.append((tids if tids else [eos_pad], txt))
        return results, round(time.monotonic() - t0, 2)


# ---------------------------------------------------------------------------
# 6. Evaluation with Full Visual-Semantic & JEV Audit
# ---------------------------------------------------------------------------
def evaluate_policy_v2(
    rt: UniModelTransformers,
    peft_model: PeftModel | None,
    val_rows: list[dict],
    tag: str,
) -> dict:
    print(f"\n=== Evaluating [{tag}] on {len(val_rows)} held-out items (temp=0.2, top_p=0.95) ===", flush=True)
    torch.manual_seed(42)
    rt.model.gradient_checkpointing_disable()
    rt.model.eval()

    glb_dir = OUT_DIR / "glb_samples" / tag
    ren_dir = OUT_DIR / "renders" / tag
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)

    details = []
    errs = Counter()
    for i, row in enumerate(val_rows):
        ids, emb, pos = prepare_prompt_tensors(rt, row)
        tok_ids, text, sec = sample_completion(rt, ids, emb, pos, max_new_tokens=640, temperature=0.2, top_p=0.95)
        glb_out = glb_dir / f"{row['safe_id']}.glb"
        ren_out = ren_dir / f"{row['safe_id']}_2view.png"
        ver = verify_sand3d_geometry_and_render(
            text,
            save_glb=glb_out,
            save_render=ren_out,
            gt_extents=row.get("gt_extents"),
            gt_mesh_count=int(row.get("gt_mesh_count", 1)),
            timeout=22,
        )
        ver = apply_visual_reward_v3(ver, rt, peft_model, row.get("gt_emb_256d"))
        jev = None
        if ver["build_ok"] and ren_out.is_file():
            try:
                jev = evaluate_jev_critic(rt, peft_model, ren_out, row["family"])
            except Exception:
                jev = None
        else:
            glb_out.unlink(missing_ok=True)
            ren_out.unlink(missing_ok=True)

        cat = classify_err(ver["error"])
        errs[cat] += 1
        details.append({
            "id": row["id"],
            "source": row["source"],
            "family": row["family"],
            "gen_sec": sec,
            "n_tokens": len(tok_ids),
            "error_category": cat,
            "verify": ver,
            "jev": jev,
            "code_preview": extract_code_and_fence(text)[0][:700],
        })
        v_s = f"{ver['visual_sim_256d']:.3f}" if ver["visual_sim_256d"] is not None else "  —  "
        j_s = f"{jev['p_accurate']:.2f}/{jev['p_proxy']:.2f}" if jev else "  — / —  "
        print(
            f"  [{tag}] {i+1:02d}/{len(val_rows)} {row['id'][:36]:36s} | syn={int(ver['syntax_ok'])} "
            f"glb={int(ver['build_ok'])} m={ver['mesh_count']} | R={ver['reward']:.3f} vis={v_s} jev={j_s} | {sec:.1f}s | {cat}",
            flush=True,
        )

    def agg(sub: list[dict]) -> dict:
        n = max(len(sub), 1)
        built = [d for d in sub if d["verify"]["build_ok"]]
        vsims = [d["verify"]["visual_sim_256d"] for d in built if d["verify"]["visual_sim_256d"] is not None]
        jevs = [d["jev"] for d in built if d["jev"] is not None]
        return {
            "n": len(sub),
            "syntax_pass_rate": round(sum(1 for d in sub if d["verify"]["syntax_ok"]) / n, 4),
            "glb_build_pass_rate": round(len(built) / n, 4),
            "glb_build_count": len(built),
            "multipart_glb_count": sum(1 for d in built if d["verify"]["mesh_count"] >= 2),
            "proxy_collapse_count": sum(1 for d in built if d["verify"]["proxy_collapse_flag"]),
            "mean_reward": round(sum(d["verify"]["reward"] for d in sub) / n, 4),
            "mean_visual_sim_built": round(sum(vsims) / max(len(vsims), 1), 4) if vsims else 0.0,
            "mean_jev_acc_built": round(sum(j["p_accurate"] for j in jevs) / max(len(jevs), 1), 4) if jevs else 0.0,
            "mean_jev_proxy_built": round(sum(j["p_proxy"] for j in jevs) / max(len(jevs), 1), 4) if jevs else 0.0,
            "mean_mesh_count_built": round(sum(d["verify"]["mesh_count"] for d in built) / max(len(built), 1), 2) if built else 0.0,
            "mean_tokens": round(sum(d["n_tokens"] for d in sub) / n, 1),
            "mean_gen_sec": round(sum(d["gen_sec"] for d in sub) / n, 2),
        }

    return {
        "overall": agg(details),
        "simready_10": agg([d for d in details if d["source"] == "simready_val"]),
        "cad_10": agg([d for d in details if d["source"] == "cad_val"]),
        "ood_6": agg([d for d in details if d["source"] == "ood_val"]),
        "error_breakdown": dict(errs),
        "details": details,
    }


# ---------------------------------------------------------------------------
# 7. Stage A (Curated Multi-Part rsLoRA SFT) & Stage B (Visual-Grounded GRPO v2)
# ---------------------------------------------------------------------------
def build_rslora_config(r: int = 32) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=r * 2,
        lora_dropout=0.05,
        bias="none",
        use_rslora=True,
        target_modules=r"model\.language_model\.layers\.\d+\..*(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)",
    )


def run_stage_a_sft(
    rt: UniModelTransformers,
    sft_rows: list[dict],
    val_rows: list[dict],
    *,
    epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 1.2e-4,
    lora_r: int = 32,
    smoke: bool = False,
) -> tuple[Path, dict]:
    sft_adp = OUT_DIR / "adapters" / "sft_v2_4b_rslora"
    stage_a_json = OUT_DIR / "stage_a_sft_v2_summary.json"
    if not smoke and stage_a_json.exists() and (sft_adp / "adapter_model.safetensors").exists():
        print("Stage A checkpoint + eval already exist — resuming directly into Stage B GRPO!", flush=True)
        return sft_adp, json.loads(stage_a_json.read_text())

    print(f"\n================ STAGE A: WePM-4B Multi-Part rsLoRA SFT (r={lora_r}, {len(sft_rows)} x {epochs} ep) ================", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)

    peft_model = get_peft_model(rt.model, build_rslora_config(r=lora_r))
    rt.model = peft_model.get_base_model()
    rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = [p for p in peft_model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    print(f"WePM-4B rsLoRA trainable params: {trainable:,} (layers=32)", flush=True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(sft_rows) * epochs) // grad_accum)
    warmup = max(2, int(total_steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) if s < warmup else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    t0 = time.monotonic()
    rt.model.train()
    opt.zero_grad(set_to_none=True)
    opt_step, micro, run_loss = 0, 0, 0.0
    loss_curve = []

    for ep in range(epochs):
        order = list(range(len(sft_rows)))
        random.Random(42 + ep).shuffle(order)
        for idx in order:
            loss = sft_loss(rt, sft_rows[idx])
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / grad_accum).backward()
            run_loss += float(loss.item())
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = round(run_loss / grad_accum, 4)
                run_loss = 0.0
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_steps:
                    loss_curve.append({"step": opt_step, "epoch": round(ep + (micro / max(len(sft_rows), 1)), 2), "loss": avg_l})
                    print(f"  [SFT-4B] step {opt_step:03d}/{total_steps} | loss={avg_l:.4f} | vram={torch.cuda.max_memory_allocated()/(2**30):.2f} GiB | {time.monotonic()-t0:.0f}s", flush=True)
            if smoke and opt_step >= 1:
                break
        if smoke and opt_step >= 1:
            break

    train_sec = round(time.monotonic() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (2**30), 3)
    sft_adp.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(sft_adp))

    if smoke:
        print(f"  [SMOKE SFT-4B OK] peak_vram={peak_vram} GiB | train_s={train_sec}s", flush=True)
        # Keep adapter cleanly unloaded before Stage B smoke
        rt.model = peft_model.unload()
        del peft_model, opt
        gc.collect()
        torch.cuda.empty_cache()
        return sft_adp, {"smoke": True, "peak_vram_gib": peak_vram}

    # Evaluate SFT-4B baseline cleanly (with disable_adapter() intact for frozen Mode E/J!)
    eval_res = evaluate_policy_v2(rt, peft_model, val_rows, tag="sft_v2_4b_rslora")
    summary = {
        "stage": "Stage A: WePM-4B Curated Multi-Part rsLoRA SFT",
        "train_samples": len(sft_rows),
        "epochs": epochs,
        "opt_steps": opt_step,
        "trainable_params": trainable,
        "train_seconds": train_sec,
        "peak_vram_gib": peak_vram,
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "eval": eval_res,
    }
    stage_a_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    _sync_file_to_drive(stage_a_json)
    _pack_bf16_adapter_to_drive(sft_adp, "p6_sft_bf16")
    print(
        f"  [SFT-4B DONE] SimReady10 GLB={eval_res['simready_10']['glb_build_pass_rate']*100:.0f}% "
        f"(multi={eval_res['simready_10']['multipart_glb_count']}) | vis={eval_res['simready_10']['mean_visual_sim_built']:.3f} | "
        f"OOD6 GLB={eval_res['ood_6']['glb_build_pass_rate']*100:.0f}%",
        flush=True,
    )

    rt.model = peft_model.unload()
    del peft_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return sft_adp, summary


def run_stage_b_visual_grpo(
    rt: UniModelTransformers,
    sft_adp: Path,
    rl_rows: list[dict],
    val_rows: list[dict],
    *,
    num_steps: int = 60,
    group_size: int = 4,
    beta_kl: float = 0.04,
    lr: float = 2.5e-5,
    smoke: bool = False,
) -> dict:
    if smoke:
        num_steps, group_size = 1, 2
    print(f"\n================ STAGE B: WePM-4B Visual-Grounded GRPO v2 ({num_steps} steps x G={group_size}, beta_KL={beta_kl}) ================", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1234)

    best_adp_dir = OUT_DIR / "adapters" / "grpo_v2_4b_visual"
    latest_adp_dir = OUT_DIR / "adapters" / "grpo_v2_4b_latest"
    final_adp_dir = OUT_DIR / "adapters" / "grpo_v2_4b_visual_final"
    resume_state_p = OUT_DIR / "grpo_resume_state.json"

    start_step = 1
    rl_curve = []
    best_ma = -1.0
    recent_r: list[float] = []
    skipped_zero_var = 0
    proxy_flags_total = 0

    init_policy_dir = sft_adp
    if not smoke and resume_state_p.exists() and (latest_adp_dir / "policy" / "adapter_model.safetensors").exists():
        st = json.loads(resume_state_p.read_text())
        rl_curve = st.get("rl_curve", [])
        recent_r = [r["mean_reward"] for r in rl_curve]
        best_ma = float(st.get("best_ma", -1.0))
        skipped_zero_var = int(st.get("skipped_zero_var", 0))
        proxy_flags_total = int(st.get("proxy_flags_total", 0))
        start_step = int(st.get("last_step", 0)) + 1
        if start_step <= num_steps:
            init_policy_dir = latest_adp_dir / "policy"
            print(f"  [RESUME] Resuming Stage B GRPO from step {start_step}/{num_steps} (best_ma={best_ma:.3f})!", flush=True)

    # Dual adapters on single shared 4B BF16 backbone: `policy` (trainable) + `ref` (frozen KL anchor)
    peft_model = PeftModel.from_pretrained(rt.model, str(init_policy_dir), adapter_name="policy", is_trainable=True)
    peft_model.load_adapter(str(sft_adp), adapter_name="ref", is_trainable=False)
    peft_model.set_adapter("policy")
    rt.model = peft_model.get_base_model()

    # Smoke-test assertion: verify disable_adapter() produces exact invariant frozen Mode E embeddings!
    if smoke:
        e_before = embed_image_256d(rt, peft_model, rl_rows[0]["image_path"])
        cos_self = cosine_sim(e_before, rl_rows[0]["gt_emb_256d"])
        print(f"  [SMOKE Frozen Mode E check] cos(disable_adapter, pre-PEFT base) = {cos_self:.6f}", flush=True)
        assert cos_self > 0.999, f"Frozen Mode E invariance failed: {cos_self}"

    params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "policy" in n]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=group_size) as ver_pool:
        for step in range(start_step, num_steps + 1):
            row = rl_rows[(step - 1) % len(rl_rows)]
            ids, emb, pos = prepare_prompt_tensors(rt, row)

            # 1. Batched on-policy rollouts with KV-Cache ENABLED (~3.3x faster)!
            peft_model.set_adapter("policy")
            rt.model.gradient_checkpointing_disable()
            rt.model.eval()

            completions, rollout_s = sample_completions_batch(
                rt, ids, emb, pos, group_size=group_size, max_new_tokens=560, temperature=0.78, top_p=0.95
            )

            # 2. Parallel isolated sand3d -> .glb -> in-process Blender 2-view render
            with tempfile.TemporaryDirectory(prefix=f"grpo_s{step}_") as rtd:
                rtd_p = Path(rtd)
                futs = [
                    ver_pool.submit(
                        verify_sand3d_geometry_and_render,
                        text,
                        save_render=rtd_p / f"g{gi}_2view.png",
                        gt_extents=row.get("gt_extents"),
                        gt_mesh_count=int(row.get("gt_mesh_count", 1)),
                        timeout=20,
                    )
                    for gi, (_, text) in enumerate(completions)
                ]
                ver_results = [f.result() for f in futs]

                # 3. GPU Frozen Mode E Visual Similarity Scoring (while temp renders exist!)
                ver_results = [
                    apply_visual_reward_v3(v, rt, peft_model, row.get("gt_emb_256d"))
                    for v in ver_results
                ]

            rewards = np.array([v["reward"] for v in ver_results], dtype=np.float32)
            mean_r = float(rewards.mean())
            std_r = float(rewards.std())
            max_r = float(rewards.max())
            glb_rate = sum(1 for v in ver_results if v["build_ok"]) / group_size
            mp_rate = sum(1 for v in ver_results if v["build_ok"] and v["mesh_count"] >= 2) / group_size
            vis_list = [v["visual_sim_256d"] for v in ver_results if v["visual_sim_256d"] is not None]
            mean_vis = float(np.mean(vis_list)) if vis_list else 0.0
            p_flags = sum(1 for v in ver_results if v["proxy_collapse_flag"])
            proxy_flags_total += p_flags
            engines = sorted({v["render_engine"] for v in ver_results if v["render_ok"]})

            recent_r.append(mean_r)
            ma10 = float(np.mean(recent_r[-10:]))

            updated = False
            mean_kl = 0.0

            # 4. GRPO Policy Gradient + Exact Schulman k3 KL Penalty
            if std_r > 1e-4 or smoke:
                adv = (rewards - mean_r) / (std_r + 1e-6) if std_r > 1e-4 else np.array([0.5, -0.5])[:group_size]

                # Precompute frozen ref log-probs (no grad, KV off)
                peft_model.set_adapter("ref")
                rt.model.eval()
                ref_lps = []
                with torch.no_grad():
                    for tok_ids, _ in completions:
                        ref_lps.append(sequence_token_logprobs(rt, ids, emb, pos, tok_ids, requires_grad=False).detach())

                # Compute trainable policy log-probs with gradient checkpointing ON to keep 4B inside 24 GB L4!
                peft_model.set_adapter("policy")
                rt.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                rt.model.train()
                opt.zero_grad(set_to_none=True)

                kl_accum = 0.0
                valid_g = 0
                for gi, (tok_ids, _) in enumerate(completions):
                    pol_lp = sequence_token_logprobs(rt, ids, emb, pos, tok_ids, requires_grad=True)
                    ref_lp = ref_lps[gi]
                    # Schulman k3 unbiased non-negative KL estimator: exp(ref - pol) - (ref - pol) - 1
                    log_ratio = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                    k3_kl = torch.exp(log_ratio) - log_ratio - 1.0
                    loss_g = (-(float(adv[gi]) * pol_lp).mean() + beta_kl * k3_kl.mean()) / group_size
                    if torch.isfinite(loss_g):
                        loss_g.backward()
                        kl_accum += float(k3_kl.mean().item())
                        valid_g += 1
                    del pol_lp, log_ratio, k3_kl, loss_g
                    torch.cuda.empty_cache()

                if valid_g > 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    mean_kl = round(kl_accum / valid_g, 5)
                    updated = True
                del ref_lps
                torch.cuda.empty_cache()
            else:
                skipped_zero_var += 1

            step_rec = {
                "step": step,
                "prompt_id": row["id"],
                "gt_meshes": int(row.get("gt_mesh_count", 1)),
                "mean_reward": round(mean_r, 4),
                "ma10_reward": round(ma10, 4),
                "max_reward": round(max_r, 4),
                "glb_pass_rate": round(glb_rate, 3),
                "multipart_rate": round(mp_rate, 3),
                "mean_visual_sim": round(mean_vis, 4),
                "kl_div": mean_kl,
                "proxy_flags": p_flags,
                "render_engines": engines,
                "updated": updated,
            }
            rl_curve.append(step_rec)
            print(
                f"  [GRPO-4B {step:02d}/{num_steps}] R={mean_r:.3f} (MA10={ma10:.3f}) | "
                f"glb={glb_rate*100:3.0f}% mp={mp_rate*100:3.0f}% vis={mean_vis:.3f} | "
                f"KL={mean_kl:.4f} | eng={engines} | roll={rollout_s:.1f}s | vram={torch.cuda.max_memory_allocated()/(2**30):.2f}G | {time.monotonic()-t0:.0f}s",
                flush=True,
            )

            if not smoke and step >= 10 and ma10 > best_ma:
                best_ma = ma10
                best_adp_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(best_adp_dir), selected_adapters=["policy"])

            if not smoke and step % 10 == 0:
                latest_adp_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(latest_adp_dir), selected_adapters=["policy"])
                resume_state_p.write_text(json.dumps({
                    "last_step": step,
                    "best_ma": best_ma,
                    "skipped_zero_var": skipped_zero_var,
                    "proxy_flags_total": proxy_flags_total,
                    "rl_curve": rl_curve,
                }, indent=2))
                curve_p = OUT_DIR / "grpo_v2_curve_partial.json"
                curve_p.write_text(json.dumps(rl_curve, indent=2))
                if step % 20 == 0:
                    _sync_file_to_drive(curve_p)
                    _pack_bf16_adapter_to_drive(latest_adp_dir / "policy", "p6_grpo_latest_bf16")
                    if (best_adp_dir / "policy" / "adapter_model.safetensors").is_file():
                        _pack_bf16_adapter_to_drive(best_adp_dir / "policy", "p6_grpo_best_bf16")

    train_sec = round(time.monotonic() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (2**30), 3)

    if smoke:
        # Also verify JEV critic works on Colab GPU before declaring pre-flight green!
        rt.model.gradient_checkpointing_disable()
        rt.model.eval()
        jev_test = evaluate_jev_critic(rt, peft_model, rl_rows[0]["image_path"], rl_rows[0]["family"])
        print(f"  [SMOKE JEV-4B OK] {jev_test}", flush=True)
        print(f"  [SMOKE GRPO-4B OK] peak_vram={peak_vram} GiB | wall={train_sec}s | render_engines={rl_curve[0]['render_engines']}", flush=True)
        return {"smoke": True, "peak_vram_gib": peak_vram, "rl_curve": rl_curve, "jev_test": jev_test}

    peft_model.set_adapter("policy")
    final_adp_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(final_adp_dir), selected_adapters=["policy"])

    eval_res = evaluate_policy_v2(rt, peft_model, val_rows, tag="grpo_v2_4b_visual")
    return {
        "stage": "Stage B: WePM-4B Visual-Grounded GRPO v2 (Mode E 256-d + Multi-Part Anti-Proxy)",
        "num_steps": num_steps,
        "group_size": group_size,
        "total_rollouts": num_steps * group_size,
        "beta_kl": beta_kl,
        "lr": lr,
        "skipped_zero_var_steps": skipped_zero_var,
        "proxy_collapse_flags_total": proxy_flags_total,
        "train_seconds": train_sec,
        "peak_vram_gib": peak_vram,
        "rl_curve": rl_curve,
        "eval": eval_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D Phase 6 — WePM-4B Max-Quality Visual-Grounded GRPO v2")
    ap.add_argument("--smoke-test", action="store_true", help="2-3 min Pre-Flight GPU/VRAM/Blender/ModeE/J validation")
    ap.add_argument("--auto-tier", action="store_true", help="Auto-scale SFT/GRPO/LoRA rank to GPU tier (ULTRA on A100/G4 >=35GB, PRO on L4)")
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--grpo-steps", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    args = ap.parse_args()

    t_all = time.monotonic()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (2**30)
    if "T4" in gpu_name:
        raise RuntimeError("Rejecting Tesla T4 (no native BF16 & insufficient VRAM for WePM-4B). Use A100, G4, or L4!")

    # GPU-Adaptive Max-Quality Tier Selection
    is_ultra = vram_gb >= 35.0
    if args.auto_tier or args.grpo_steps is None:
        if is_ultra:
            tier = "ULTRA_MAX_QUALITY (A100/G4 >=35GB)"
            n_sim, n_art, n_obj, n_cad, n_rl = 900, 1300, 2200, 600, 120
            grpo_steps = args.grpo_steps or 120
        else:
            tier = "PRO_BALANCED (L4 24GB)"
            n_sim, n_art, n_obj, n_cad, n_rl = 600, 600, 900, 300, 80
            grpo_steps = args.grpo_steps or 80
    else:
        tier = "CUSTOM"
        n_sim, n_art, n_obj, n_cad, n_rl = 500, 450, 500, 150, 60
        grpo_steps = args.grpo_steps

    print(
        f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | mode={'SMOKE TEST' if args.smoke_test else tier} | "
        f"rsLoRA r={args.lora_r} | target SFT={n_sim+n_art+n_obj+n_cad} | GRPO={grpo_steps}xG={args.group_size}",
        flush=True,
    )

    rt = load_wepm_4b_bf16()
    print(f"Loaded WePocketModel1.0-4B BF16 | alloc={torch.cuda.memory_allocated()/(2**30):.2f} GiB", flush=True)

    sft_rows, rl_rows, val_rows = prepare_datasets_v2(
        rt,
        n_sft_sim=n_sim,
        n_sft_art=n_art,
        n_sft_obj=n_obj,
        n_sft_cad=n_cad,
        n_rl_pool=n_rl,
        smoke=args.smoke_test,
    )
    rag_export = {} if args.smoke_test else export_local_rag_index(rt, sft_rows)
    sft_adp, stage_a = run_stage_a_sft(
        rt, sft_rows, val_rows, epochs=args.sft_epochs, lora_r=args.lora_r, smoke=args.smoke_test
    )
    stage_b = run_stage_b_visual_grpo(
        rt, sft_adp, rl_rows, val_rows, num_steps=grpo_steps, group_size=args.group_size, smoke=args.smoke_test
    )

    if args.smoke_test:
        print("\n============================================================")
        print("PRE-FLIGHT SMOKE TEST PASSED 100%! SAFE TO LAUNCH FULL RUN!")
        print(f"  SFT Peak VRAM : {stage_a['peak_vram_gib']:.2f} GiB")
        print(f"  GRPO Peak VRAM: {stage_b['peak_vram_gib']:.2f} GiB / {vram_gb:.1f} GiB available")
        print("============================================================", flush=True)
        return

    payload = {
        "gpu": gpu_name,
        "date": time.strftime("%Y-%m-%d"),
        "base_model": "tencent/WePocketModel1.0-4B",
        "sft_train_size": len(sft_rows),
        "rl_pool_size": len(rl_rows),
        "val_size": len(val_rows),
        "rag_5000_export": rag_export,
        "runs": {
            "sft_v2_4b_rslora": stage_a,
            "grpo_v2_4b_visual": stage_b,
        },
        "total_wall_seconds": round(time.monotonic() - t_all, 1),
    }
    out_json = OUT_DIR / "phase6_v2_4b_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Real-time final Drive persistence (so zero bytes can ever be lost on idle disconnect!)
    if _drive_available():
        _sync_file_to_drive(out_json)
        _pack_bf16_adapter_to_drive(OUT_DIR / "adapters" / "grpo_v2_4b_visual_final" / "policy", "p6_grpo_final_bf16")
        if (OUT_DIR / "adapters" / "grpo_v2_4b_visual" / "policy" / "adapter_model.safetensors").is_file():
            _pack_bf16_adapter_to_drive(OUT_DIR / "adapters" / "grpo_v2_4b_visual" / "policy", "p6_grpo_best_bf16")
        assets_zip = Path("/content/p6_results_and_assets.zip")
        assets_zip.unlink(missing_ok=True)
        subprocess.run(
            ["zip", "-rq", str(assets_zip), "phase6_v2_4b_results.json", "stage_a_sft_v2_summary.json", "grpo_v2_curve_partial.json", "glb_samples", "renders"],
            cwd=str(OUT_DIR),
            check=True,
        )
        _sync_file_to_drive(assets_zip)
        assets_zip.unlink(missing_ok=True)
        sent = OUT_DIR / "DONE_SENTINEL.txt"
        sent.write_text(f"DONE {time.strftime('%Y-%m-%d %H:%M:%S')} | wall={payload['total_wall_seconds']}s\n")
        _sync_file_to_drive(sent)

    print("\n============================================================")
    print("PHASE 6 POCKET3D v2 (WePM-4B VISUAL-GROUNDED GRPO) SUCCEEDED!")
    print(f"Saved: {out_json} | Total wall: {payload['total_wall_seconds']/60:.1f} min")
    for k, r in payload["runs"].items():
        s10 = r["eval"]["simready_10"]
        ood = r["eval"]["ood_6"]
        print(
            f"  {k:20s} | Sim10 GLB={s10['glb_build_pass_rate']*100:4.0f}% (mp={s10['multipart_glb_count']}, vis={s10['mean_visual_sim_built']:.3f}, R={s10['mean_reward']:.3f}) | "
            f"OOD6 GLB={ood['glb_build_pass_rate']*100:4.0f}% (mp={ood['multipart_glb_count']}, vis={ood['mean_visual_sim_built']:.3f})"
        )
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
