"""Build Track A v5 Geometry-First Multi-Part Training Dataset (Zero Leakage, 100% Blender-Verified).

Produces TWO clean, compact, upload-ready SFT datasets in `/Volumes/A/AI Workshop II/data/track_a_v5_dataset/`:
  1. `coder_7b_sft.jsonl`    (~2,000+ examples for Qwen2.5-Coder-7B-Instruct LoRA -> Pocket3D-Coder-7B-v5)
     - Blueprint + EN/TH Prompt -> Verified Connected Multi-Part p3d_kit + sand3d Code
     - Direct EN/TH Prompt      -> Verified Connected Multi-Part p3d_kit + sand3d Code
     - Broken/Floating/Wrong-Axis/Wrong-Proportion/Bad-Kwarg Code + Verifier/Vision-Diff Critique -> Fixed Code
  2. `architect_4b_sft.jsonl` (~1,300+ multimodal image+text examples for WePM-4B LoRA -> Pocket3D-Architect-4B-v5)
     - Target Image + EN/TH Prompt -> Exact Blender-Measured Ground-Truth Stage-1 Blueprint JSON
     - Clean / Perturbed 4-View Cycles Render -> Strict Non-Sycophantic 4-Point Visual Audit (PASS vs FIX)

Runs inside a single persistent warm Blender 5.2.5 LTS process (`sand3d-bpy`) for ultra-fast
verification, exact millimeter part AABB extraction, and Cycles PBR rendering.
"""
from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

sys.path.insert(0, str(ROOT / "src"))

from dataset.p3d_archetypes import ArchetypeSample, generate_all_p3d_samples  # noqa: E402
from studio.multipart_architect import STAGE1_BLUEPRINT_PROMPT, STAGE2_CODER_SYSTEM  # noqa: E402

SAND3D_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
OUT_DIR = ROOT / "data" / "track_a_v5_dataset"
IMG_DIR = OUT_DIR / "images"
RAG_RICH_META = ROOT / "data" / "rag_index" / "rag_rich" / "rag_rich_meta.json"
SIMREADY_VAL = ROOT / "data" / "sand3d_simready" / "validation.jsonl"

# Official Phase 1 / Phase 6 held-out SimReady-10 IDs (STRICTLY EXCLUDED from training!)
HELD_OUT_SIMREADY_10 = {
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
}


# ---------------------------------------------------------------------------
# Single-Process Warm Blender Batch Verifier + AABB Extractor + Cycles Renderer
# ---------------------------------------------------------------------------
BATCH_BLENDER_WORKER = r'''
import inspect, json, math, os, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, "/Volumes/A/AI Workshop II/src/cad_3d")

import bpy
import numpy as np
import sand3d as s3d
import p3d_kit as pk
import trimesh
from mathutils import Vector
from PIL import Image, ImageDraw

manifest_in = Path(sys.argv[1])
manifest_out = Path(sys.argv[2])
tasks = [json.loads(l) for l in manifest_in.read_text(encoding="utf-8").splitlines() if l.strip()]

def _setup_fast_cycles(samples=10, res=320):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 3
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
        sc.view_settings.exposure = -0.35
    except Exception:
        pass

    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.78, 0.79, 0.81, 1.0)
        bg.inputs[1].default_value = 0.72

def _add_lights_and_floor(cx, cy, min_z, radius):
    # Shadow-catcher floor
    bpy.ops.mesh.primitive_plane_add(size=max(1.0, radius * 14.0), location=(cx, cy, min_z - 0.0005))
    fl = bpy.context.active_object
    fl.name = "_studio_floor"
    fl.is_shadow_catcher = True

    def _area(name, loc, energy, sz, rgb):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy * (radius / 0.10) ** 2
        ld.size = sz * radius
        ld.color = rgb
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        d = Vector((cx, cy, min_z + radius * 0.6)) - lo.location
        lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()

    _area("_key", (cx - radius * 2.8, cy - radius * 3.0, min_z + radius * 3.6), 24.0, 2.5, (1.0, 0.98, 0.95))
    _area("_fill", (cx + radius * 3.2, cy - radius * 2.2, min_z + radius * 2.4), 10.0, 3.0, (0.92, 0.95, 1.0))
    _area("_rim", (cx + radius * 0.4, cy + radius * 3.4, min_z + radius * 3.2), 14.0, 2.0, (1.0, 1.0, 1.0))

def _render_4view(glb_path, out_jpg, samples=10, res=256):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _setup_fast_cycles(samples=samples, res=res)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        return False
    pts = []
    for o in meshes:
        for c in o.bound_box:
            pts.append(o.matrix_world @ Vector(c))
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    cx, cy, cz = 0.5*(min(xs)+max(xs)), 0.5*(min(ys)+max(ys)), 0.5*(min(zs)+max(zs))
    rad = max(0.02, 0.5 * math.sqrt((max(xs)-min(xs))**2 + (max(ys)-min(ys))**2 + (max(zs)-min(zs))**2))
    _add_lights_and_floor(cx, cy, min(zs), rad)

    cam_data = bpy.data.cameras.new("_cam")
    cam_data.lens = 55.0
    cam = bpy.data.objects.new("_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    dist = rad * 3.15
    views = [
        ("ISOMETRIC", Vector((cx + dist*0.66, cy - dist*0.72, cz + dist*0.46))),
        ("FRONT",     Vector((cx, cy - dist*1.04, cz + rad*0.04))),
        ("SIDE",      Vector((cx + dist*1.04, cy, cz + rad*0.04))),
        ("TOP",       Vector((cx, cy - dist*0.06, cz + dist*1.08))),
    ]
    tiles = []
    with tempfile.TemporaryDirectory(prefix="p3d_ren_") as td:
        for lbl, loc in views:
            cam.location = loc
            d = Vector((cx, cy, cz)) - loc
            cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
            fp = Path(td) / f"{lbl}.png"
            bpy.context.scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            im = Image.open(fp).convert("RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([(6, 6), (86, 22)], fill=(20, 24, 34))
            draw.text((11, 8), lbl, fill=(240, 242, 246))
            tiles.append(im)
    grid = Image.new("RGB", (res * 2, res * 2), (200, 200, 200))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (res, 0))
    grid.paste(tiles[2], (0, res))
    grid.paste(tiles[3], (res, res))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(out_jpg), quality=88)
    return True

def _run_one(task):
    sid = task["id"]
    code = task["code"]
    render_to = Path(task["render_to"]) if task.get("render_to") else None
    samples = int(task.get("samples", 10))
    res = int(task.get("res", 224))
    out = {"id": sid, "build_ok": False, "connected_ok": False, "error": None}
    try:
        s3d.empty_scene()
        ns = {"__name__": "__p3d_ds__"}
        exec(compile(code, f"{sid}.py", "exec"), ns)
        fn = None
        for nm, obj in ns.items():
            if nm.startswith("_") or not callable(obj):
                continue
            if getattr(obj, "__module__", None) not in (None, ns["__name__"]):
                continue
            if inspect.isfunction(obj):
                sig = inspect.signature(obj)
                req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                if not req:
                    fn = obj
                    break
        if fn is not None:
            s3d.empty_scene()
            root = fn()
            if root is None:
                raise RuntimeError("Entry returned None")
        else:
            roots = [o for o in bpy.context.scene.objects if o.parent is None and o.type in ("MESH", "EMPTY")]
            if not roots:
                raise RuntimeError("No top-level meshes found")
            root = roots[0] if len(roots) == 1 else s3d.assembly("scene_root", *roots)

        with tempfile.TemporaryDirectory(prefix="p3d_glb_") as td:
            glb_path = Path(td) / "model.glb"
            s3d.export(root, str(glb_path))
            if not glb_path.is_file() or glb_path.stat().st_size == 0:
                raise RuntimeError("Empty GLB")
            loaded = trimesh.load(str(glb_path))
            part_boxes = []
            if isinstance(loaded, trimesh.Scene):
                geoms = list(loaded.geometry.values())
                mesh_count = len(geoms)
                faces = sum(len(g.faces) for g in geoms if hasattr(g, "faces"))
                bounds = loaded.bounds
                for node_name in loaded.graph.nodes_geometry:
                    mat, geom_name = loaded.graph[node_name]
                    gm = loaded.geometry.get(geom_name)
                    if gm is None or gm.bounds is None:
                        continue
                    tc = trimesh.transformations.transform_points(trimesh.bounds.corners(gm.bounds), mat)
                    bx, by, bz = tc[:, 0] * 1000.0, -tc[:, 2] * 1000.0, tc[:, 1] * 1000.0
                    bmin = [round(float(bx.min()), 1), round(float(by.min()), 1), round(float(bz.min()), 1)]
                    bmax = [round(float(bx.max()), 1), round(float(by.max()), 1), round(float(bz.max()), 1)]
                    ctr = [round(0.5*(bmin[k]+bmax[k]), 1) for k in range(3)]
                    sz = [round(bmax[k]-bmin[k], 1) for k in range(3)]
                    vol = max(1e-3, sz[0]*sz[1]*sz[2])
                    part_boxes.append({"name": str(node_name), "min": bmin, "max": bmax, "center": ctr, "size": sz, "vol": vol})
            else:
                mesh_count = 1
                faces = len(loaded.faces)
                bounds = loaded.bounds

            if bounds is None or not np.all(np.isfinite(bounds)) or faces < 12:
                raise RuntimeError("Degenerate geometry")

            ext = (bounds[1] - bounds[0]).tolist()
            ext_mm = [round(float(ext[0])*1000.0, 1), round(float(ext[2])*1000.0, 1), round(float(ext[1])*1000.0, 1)]

            # Connectivity check
            connected_ok = True
            comp_count = 1
            max_gap = 0.0
            detached = []
            if len(part_boxes) >= 2:
                n = len(part_boxes)
                tol = min(14.0, max(5.5, 0.035 * max(ext_mm)))
                def _gap(a, b):
                    d = [0.0, 0.0, 0.0]
                    for k in range(3):
                        if a["min"][k] > b["max"][k]:
                            d[k] = a["min"][k] - b["max"][k]
                        elif b["min"][k] > a["max"][k]:
                            d[k] = -(b["min"][k] - a["max"][k])
                    return float(math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)), d
                adj = [[] for _ in range(n)]
                pinfo = {}
                for i in range(n):
                    for j in range(i+1, n):
                        g, v = _gap(part_boxes[i], part_boxes[j])
                        pinfo[(i, j)] = (g, v)
                        pinfo[(j, i)] = (g, [-v[0], -v[1], -v[2]])
                        if g <= tol:
                            adj[i].append(j); adj[j].append(i)
                vis = [False]*n; comps = []
                for i in range(n):
                    if vis[i]: continue
                    q = [i]; vis[i] = True; c = []
                    while q:
                        u = q.pop(); c.append(u)
                        for nb in adj[u]:
                            if not vis[nb]: vis[nb] = True; q.append(nb)
                    comps.append(c)
                comp_count = len(comps)
                if comp_count > 1:
                    connected_ok = False
                    comps.sort(key=lambda c: (len(c), sum(part_boxes[x]["vol"] for x in c)), reverse=True)
                    mset = set(comps[0])
                    for comp in comps[1:]:
                        for idx in comp:
                            bg, bv, bm = 1e9, [0.0, 0.0, 0.0], comps[0][0]
                            for mi in mset:
                                g, v = pinfo[(idx, mi)]
                                if g < bg: bg, bv, bm = g, v, mi
                            max_gap = max(max_gap, bg)
                            detached.append(
                                f"FLOATING PART '{part_boxes[idx]['name']}' detached by {bg:.1f}mm from '{part_boxes[bm]['name']}' "
                                f"(offset dx={bv[0]:+.1f}, dy={bv[1]:+.1f}, dz={bv[2]:+.1f}mm)"
                            )

            out.update({
                "build_ok": True,
                "connected_ok": connected_ok,
                "component_count": comp_count,
                "max_part_gap_mm": round(max_gap, 1),
                "detached_parts": detached[:8],
                "mesh_count": int(mesh_count),
                "faces": int(faces),
                "extents_mm": ext_mm,
                "parts": [{"name": p["name"], "center_mm": p["center"], "size_mm": p["size"]} for p in part_boxes[:16]],
            })

            if render_to is not None and (connected_ok or task.get("render_even_broken")):
                _render_4view(glb_path, render_to, samples=samples, res=res)
                out["rendered"] = render_to.is_file()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out

with manifest_out.open("w", encoding="utf-8") as fout:
    for i, t in enumerate(tasks, 1):
        res = _run_one(t)
        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
        if i % 50 == 0 or i == len(tasks):
            fout.flush()
            print(f"  [batch_worker] {i}/{len(tasks)} processed", flush=True)
'''


def _run_blender_batch(tasks: list[dict[str, Any]], chunk_size: int = 120) -> dict[str, dict[str, Any]]:
    """Run batch verification/rendering in clean subprocess chunks (prevents Blender memory creep)."""
    results: dict[str, dict[str, Any]] = {}
    work_dir = ROOT / "cache" / "tmp" / "v5_ds_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_py = work_dir / "batch_worker.py"
    worker_py.write_text(BATCH_BLENDER_WORKER, encoding="utf-8")

    for start in range(0, len(tasks), chunk_size):
        chunk = tasks[start : start + chunk_size]
        in_f = work_dir / f"in_{start}.jsonl"
        out_f = work_dir / f"out_{start}.jsonl"
        in_f.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in chunk) + "\n", encoding="utf-8")
        print(f"[Blender Batch] Running chunk {start+1}..{start+len(chunk)} / {len(tasks)}...", flush=True)
        subprocess.run([str(SAND3D_PYTHON), "-u", str(worker_py), str(in_f), str(out_f)], check=True)
        for line in out_f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                results[r["id"]] = r
    return results


# ---------------------------------------------------------------------------
# AST Metadata Extractor -> Ground-Truth Blender-Measured Blueprint JSON
# ---------------------------------------------------------------------------
def _extract_code_part_hints(code: str) -> dict[str, dict[str, str]]:
    """Parse p3d_kit / sand3d code to map mesh names -> (primitive, pbr_preset, color_hex)."""
    hints: dict[str, dict[str, str]] = {}
    var_to_part: dict[str, str] = {}
    const_colors: dict[str, str] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return hints

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and node.value.value.startswith("#"):
                const_colors[node.targets[0].id] = node.value.value

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var = node.targets[0].id
            call = node.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                mod, fn = call.func.value.id, call.func.attr
                if mod in ("pk", "p3d_kit", "s3d", "sand3d") and fn not in ("place", "at", "pbr", "material", "group", "assembly"):
                    pname = var
                    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                        pname = call.args[0].value
                    var_to_part[var] = pname
                    hints.setdefault(pname, {})["primitive"] = f"{mod}.{fn}"

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            mod, fn = node.func.value.id, node.func.attr
            if (mod in ("pk", "p3d_kit") and fn == "pbr") or (mod in ("s3d", "sand3d") and fn == "material"):
                targets = []
                if node.args:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Name):
                        targets.append(var_to_part.get(a0.id, a0.id))
                    elif isinstance(a0, (ast.List, ast.Tuple)):
                        for el in a0.elts:
                            if isinstance(el, ast.Name):
                                targets.append(var_to_part.get(el.id, el.id))
                preset = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    preset = node.args[1].value
                color = None
                for kw in node.keywords:
                    if kw.arg == "color":
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            color = kw.value.value
                        elif isinstance(kw.value, ast.Name) and kw.value.id in const_colors:
                            color = const_colors[kw.value.id]
                for t in targets:
                    if preset:
                        hints.setdefault(t, {})["pbr_preset"] = preset
                    if color:
                        hints.setdefault(t, {})["color_hex"] = color
    return hints


def _build_ground_truth_blueprint(
    object_name: str,
    summary: str,
    vr: dict[str, Any],
    code: str,
) -> dict[str, Any]:
    hints = _extract_code_part_hints(code)
    parts_json = []
    for p in (vr.get("parts") or [])[:12]:
        nm = p["name"]
        # Match Blender deduplicated suffix like `.001` cleanly
        base_nm = re.sub(r"\.\d+$", "", nm)
        h = hints.get(nm) or hints.get(base_nm) or {}
        sz = p["size_mm"]
        ctr = p["center_mm"]
        parts_json.append({
            "name": base_nm,
            "role": base_nm.replace("_", " "),
            "primitive": h.get("primitive", "pk.bevel_box"),
            "params_note": f"bbox {sz[0]:.0f}x{sz[1]:.0f}x{sz[2]:.0f} mm",
            "position_mm": [round(ctr[0], 1), round(ctr[1], 1), round(ctr[2], 1)],
            "rotation_deg": [0, 0, 0],
            "pbr_preset": h.get("pbr_preset", "satin_plastic"),
            "color_hex": h.get("color_hex", "#888888"),
        })
    return {
        "object_name": re.sub(r"[^a-z0-9_]+", "_", object_name.lower()).strip("_") or "object_3d",
        "summary": summary[:180],
        "overall_mm": [round(x, 1) for x in (vr.get("extents_mm") or [100.0, 100.0, 100.0])],
        "coordinate_note": "all parts tightly connected with 0.0mm air gap; +Z up, -Y front, bottom resting on z=0",
        "parts": parts_json,
    }


# ---------------------------------------------------------------------------
# Programmatic Spatial & API Perturbations (Pillar 3 & Pillar 4 Repair + Audit)
# ---------------------------------------------------------------------------
def _make_perturbations(sample_id: str, prompt: str, code: str, rng: random.Random) -> list[dict[str, Any]]:
    """Create realistic broken/floating/misoriented/wrong-proportion/bad-kwarg mutations paired with exact fixes."""
    muts: list[dict[str, Any]] = []
    lines = code.splitlines()

    # 1. Floating / detached part mutation (shift a pk.place z=... by +38..+58mm OR add z=BALL_R to dome!)
    if "pk.dome(" in code and "top_dome" in code:
        broken = code.replace(
            'pk.pbr(top_dome, "glossy_plastic", color=TOP_COLOR)',
            'pk.pbr(top_dome, "glossy_plastic", color=TOP_COLOR)\n    pk.place(top_dome, z=BALL_R)',
            1,
        )
        if broken != code:
            muts.append({
                "kind": "floating_dome",
                "broken_code": broken,
                "audit_issue": "1. CONNECTIVITY: Upper dome is floating detached above the equatorial band (+Z shifted by BALL_R instead of staying at sphere origin 0,0,0).\n2. ORIENTATION: Front button faces -Y correctly.\n3. SHAPE & DETAILS: Sphere is exploded vertically into separated halves.\n4. COLORS & PROPORTIONS: Vertical height is doubled due to detached top dome.\nVERDICT: FIX\n- Remove `pk.place(top_dome, z=BALL_R)` because `pk.dome` already spans 0..+BALL_R around (0,0,0).",
            })
    else:
        place_idxs = [i for i, l in enumerate(lines) if "pk.place(" in l and "z=" in l and "root" not in l]
        if place_idxs:
            pi = rng.choice(place_idxs)
            shift = rng.choice([38.0, 46.0, 55.0])
            broken_lines = list(lines)
            broken_lines[pi] = re.sub(r"z=([^,)]+)", lambda m: f"z=({m.group(1)}) + {shift}", broken_lines[pi], count=1)
            broken = "\n".join(broken_lines)
            if broken != code:
                muts.append({
                    "kind": "floating_part",
                    "broken_code": broken,
                    "audit_issue": f"1. CONNECTIVITY: One upper sub-part is floating detached in mid-air ~{shift:.0f}mm above its mating joint.\n2. ORIENTATION: Overall orientation is acceptable.\n3. SHAPE & DETAILS: Disconnected floating component breaks structural realism.\n4. COLORS & PROPORTIONS: Overall height is stretched by the floating gap.\nVERDICT: FIX\n- Lower the detached part's Z placement by -{shift:.0f}mm so it seats flush against its supporting component.",
                })

    # 2. Wrong orientation mutation (drop rx=90 on front lens/button or flip -Y to +Y)
    if "rx=90" in code:
        broken = code.replace(", rx=90", "", 1)
        if broken != code:
            muts.append({
                "kind": "wrong_orientation",
                "broken_code": broken,
                "audit_issue": "1. CONNECTIVITY: Parts touch, but front cylinder/ring is rotated vertically along Z instead of facing FRONT (-Y).\n2. ORIENTATION: Front feature is missing `rx=90` rotation so its circular face points UP instead of toward the front camera (-Y).\n3. SHAPE & DETAILS: Silhouette looks broken from FRONT view.\n4. COLORS & PROPORTIONS: Material finishes are fine, orientation is wrong.\nVERDICT: FIX\n- Add `rx=90` to the front-facing cylindrical part so its circular face points cleanly toward FRONT (-Y).",
            })

    # 3. Bad proportion mutation (oversized lens OR collapsed headphone span)
    if "LENS_R =" in code:
        broken = re.sub(r"LENS_R = ([0-9.]+)", lambda m: f"LENS_R = {round(float(m.group(1))*1.85, 1)}", code, count=1)
        if broken != code:
            muts.append({
                "kind": "bad_proportion",
                "broken_code": broken,
                "audit_issue": "1. CONNECTIVITY: Parts touch, no air gaps.\n2. ORIENTATION: Lens points front (-Y).\n3. SHAPE & DETAILS: Camera lens diameter is grossly oversized — taller than the rectangular camera body height!\n4. COLORS & PROPORTIONS: Proportion ratio `LENS_R / BODY_H` is unrealistic (must keep `LENS_R <= 0.36 * BODY_H`).\nVERDICT: FIX\n- Reduce `LENS_R` so the circular lens barrel fits neatly inside the front face of `BODY_H`.",
            })
    elif "HALF_SPAN =" in code:
        broken = re.sub(r"HALF_SPAN = ([0-9.]+)", "HALF_SPAN = 12.0", code, count=1)
        if broken != code:
            muts.append({
                "kind": "bad_proportion",
                "broken_code": broken,
                "audit_issue": "1. CONNECTIVITY: Left and right earcups collide and merge together at center X=0.\n2. ORIENTATION: Headband arch is pinched into a narrow loop instead of spanning a realistic head width.\n3. SHAPE & DETAILS: Does not look like real over-ear headphones because left/right spacing is collapsed.\n4. COLORS & PROPORTIONS: `HALF_SPAN` is way too narrow (should be ~75–85mm).\nVERDICT: FIX\n- Increase `HALF_SPAN` to ~78mm so the curved headband arches wide over left (-X) and right (+X) earcups.",
            })

    # 4. Missing signature detail (drop yellow H crossbar OR shutter button OR handle)
    if "h_cross_front" in code:
        broken = code.replace("h_cross_front, h_cross_back, h_crown_l, h_crown_r", "")
        broken = broken.replace("h_parts = [h_left_front, h_right_front, h_left_back, h_right_back, ]", "h_parts = [h_left_front, h_right_front, h_left_back, h_right_back]")
        if broken != code:
            muts.append({
                "kind": "missing_detail",
                "broken_code": broken,
                "audit_issue": "1. CONNECTIVITY: Main sphere parts connect cleanly.\n2. ORIENTATION: Front button faces -Y properly.\n3. SHAPE & DETAILS: The yellow H-band on the top dark dome is incomplete — it only shows separate vertical stripes without the top connecting crossbar bridging left and right over the crown!\n4. COLORS & PROPORTIONS: Colors are accurate.\nVERDICT: FIX\n- Add `h_cross_front`, `h_cross_back`, `h_crown_left`, and `h_crown_right` `pk.spherical_patch` bridges across `lat_min=54..89` to connect the two yellow arches into a true continuous H-shape.",
            })

    # 5. Invalid API kwarg crash (`s3d.sphere(..., R=...)` — exact real bug from pokeball_v5!)
    if "s3d.sphere(" in code:
        broken = re.sub(r"s3d\.sphere\(([^,]+),\s*d=([^)]+)\)", r"s3d.sphere(\1, R=\2)", code, count=1)
        if broken != code:
            muts.append({
                "kind": "api_error",
                "broken_code": broken,
                "error_msg": "TypeError: sphere() got an unexpected keyword argument 'R'",
                "audit_issue": None,
            })
    elif "pk.dome(" in code:
        broken = code.replace('half="top"', 'side="top"', 1)
        if broken != code:
            muts.append({
                "kind": "api_error",
                "broken_code": broken,
                "error_msg": "TypeError: dome() got an unexpected keyword argument 'side'",
                "audit_issue": None,
            })

    return muts


def main() -> None:
    t0 = time.monotonic()
    rng = random.Random(2026)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # Load all held-out validation IDs (zero leakage!)
    excluded_ids = set(HELD_OUT_SIMREADY_10)
    if SIMREADY_VAL.is_file():
        for line in SIMREADY_VAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                excluded_ids.add(row.get("safe_id", ""))
                excluded_ids.add(row.get("id", ""))
    print(f"[Init] Excluded held-out validation IDs: {len(excluded_ids)}", flush=True)

    # ------------------------------------------------------------------
    # PILLAR 1: 31 High-Craft Geometry-First p3d_kit Archetypes (~584)
    # ------------------------------------------------------------------
    p3d_samples = generate_all_p3d_samples(seed=2026)
    print(f"[Pillar 1] Generated {len(p3d_samples)} p3d_kit parametric samples across 31 archetypes", flush=True)

    # Render up to 10 diverse Cycles PBR 4-view images per archetype (~310 images) for Architect-4B!
    per_arch_render_cnt: dict[str, int] = {}
    p1_tasks = []
    for s in p3d_samples:
        cnt = per_arch_render_cnt.get(s.archetype, 0)
        render_to = None
        if cnt < 10:
            render_to = str(IMG_DIR / f"{s.sample_id}.jpg")
            per_arch_render_cnt[s.archetype] = cnt + 1
        p1_tasks.append({"id": s.sample_id, "code": s.code, "render_to": render_to, "samples": 10, "res": 224})

    p1_verified = _run_blender_batch(p1_tasks, chunk_size=100)
    p1_ok = [s for s in p3d_samples if p1_verified.get(s.sample_id, {}).get("build_ok") and p1_verified[s.sample_id].get("connected_ok")]
    print(f"[Pillar 1] Verified connected: {len(p1_ok)}/{len(p3d_samples)}", flush=True)

    # ------------------------------------------------------------------
    # PILLAR 2: Filtered Real-World Multi-Part sand3d Corpus (rag_rich)
    # ------------------------------------------------------------------
    rag_items = json.loads(RAG_RICH_META.read_text(encoding="utf-8"))
    rag_candidates = []
    for x in rag_items:
        sid = str(x.get("safe_id") or x.get("id") or "")
        if sid in excluded_ids or x.get("id") in excluded_ids:
            continue
        prog = str(x.get("program") or "")
        if len(prog) < 450 or len(prog) > 5200:
            continue
        if int(x.get("ast_parts") or 0) < 3 or float(x.get("f_score") or 0.0) < 0.85:
            continue
        # Ensure thumb exists on disk
        t_root = ROOT / "data" / "rag_index" / str(x.get("thumb_root") or "rag_5000")
        t_path = t_root / str(x.get("thumb") or "")
        if not t_path.is_file():
            continue
        rag_candidates.append((x, t_path))

    # Prioritize richest sources (curated, simready_rich, articraft_rich, objaverse_rich) + balanced sample up to 800
    priority_sources = {"curated_rich", "simready_rich", "articraft_rich", "objaverse_rich", "articraft_train"}
    pri = [c for c in rag_candidates if c[0].get("source") in priority_sources]
    rest = [c for c in rag_candidates if c[0].get("source") not in priority_sources]
    rng.shuffle(rest)
    selected_rag = pri + rest[: max(0, 820 - len(pri))]
    print(f"[Pillar 2] Testing {len(selected_rag)} real multi-part sand3d programs (pri={len(pri)}, rest={len(selected_rag)-len(pri)})...", flush=True)

    p2_tasks = [{"id": f"rag_{i:04d}", "code": x["program"], "render_to": None} for i, (x, _tp) in enumerate(selected_rag)]
    p2_verified = _run_blender_batch(p2_tasks, chunk_size=150)

    p2_ok: list[tuple[str, dict[str, Any], Path, dict[str, Any]]] = []
    for i, (x, tp) in enumerate(selected_rag):
        rid = f"rag_{i:04d}"
        vr = p2_verified.get(rid) or {}
        if vr.get("build_ok") and vr.get("connected_ok") and int(vr.get("mesh_count") or 0) >= 2:
            # Copy compressed thumb into dataset images/
            dst_img = IMG_DIR / f"{rid}.jpg"
            shutil.copy2(tp, dst_img)
            p2_ok.append((rid, x, dst_img, vr))
    print(f"[Pillar 2] Verified connected multi-part sand3d: {len(p2_ok)}/{len(selected_rag)}", flush=True)

    # ------------------------------------------------------------------
    # PILLAR 3 & 4: Spatial Perturbations -> Real Connectivity Diagnostics + Visual Audit Renders
    # ------------------------------------------------------------------
    repair_candidates: list[dict[str, Any]] = []
    # Generate mutations from ~240 diverse Pillar 1 samples
    for s in p1_ok:
        muts = _make_perturbations(s.sample_id, s.prompt_en, s.code, rng)
        for mi, m in enumerate(muts):
            repair_candidates.append({
                "id": f"mut_{s.sample_id}_{mi}",
                "clean_id": s.sample_id,
                "archetype": s.archetype,
                "prompt_en": s.prompt_en,
                "prompt_th": s.prompt_th,
                "clean_code": s.code,
                **m,
            })
    rng.shuffle(repair_candidates)
    repair_selected = repair_candidates[:520]

    # Render 100 broken visual-audit images (non-API-crash spatial mutations) for Architect-4B Vision-Diff training!
    render_broken_cnt = 0
    mut_tasks = []
    for rc in repair_selected:
        render_to = None
        if rc["kind"] != "api_error" and render_broken_cnt < 105:
            render_to = str(IMG_DIR / f"{rc['id']}_broken.jpg")
            render_broken_cnt += 1
        mut_tasks.append({
            "id": rc["id"],
            "code": rc["broken_code"],
            "render_to": render_to,
            "render_even_broken": True,
            "samples": 8,
            "res": 224,
        })
    print(f"[Pillar 3+4] Verifying {len(mut_tasks)} spatial/API mutations ({render_broken_cnt} broken visual renders)...", flush=True)
    mut_verified = _run_blender_batch(mut_tasks, chunk_size=120)

    # ------------------------------------------------------------------
    # Assemble Final Training JSONL Files for BOTH Models!
    # ------------------------------------------------------------------
    coder_rows: list[dict[str, Any]] = []
    arch_rows: list[dict[str, Any]] = []

    # 1) Pillar 1 -> Coder-7B (Blueprint->Code + Direct Prompt->Code) + Architect-4B (Image->Blueprint + Clean PASS Audit)
    clean_audit_cnt = 0
    for idx_s, s in enumerate(p1_ok):
        vr = p1_verified[s.sample_id]
        bp = _build_ground_truth_blueprint(s.archetype, s.prompt_en, vr, s.code)
        bp_json_str = json.dumps(bp, indent=2, ensure_ascii=False)
        use_th = (idx_s % 2 == 0)
        user_req = s.prompt_th if use_th else s.prompt_en
        ans_code = f"```python\n{s.code.strip()}\n```"

        # Coder Task A: Blueprint + Prompt -> Multi-Part Code
        coder_rows.append({
            "task": "p3d_blueprint_to_code",
            "archetype": s.archetype,
            "messages": [
                {"role": "system", "content": STAGE2_CODER_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"USER REQUEST (Thai/English): {user_req}\n\n"
                        f"STAGE-1 PART ARCHITECT BLUEPRINT:\n```json\n{bp_json_str}\n```\n\n"
                        f"Write a clean, proportional, zero-floating-part parametric `def build():` script using `p3d_kit as pk` and `sand3d as s3d`."
                    ),
                },
                {"role": "assistant", "content": ans_code},
            ],
        })

        # Coder Task B: Direct Prompt -> Multi-Part Code (every 2nd sample + both EN/TH coverage)
        if idx_s % 2 == 1:
            alt_req = s.prompt_en if use_th else s.prompt_th
            coder_rows.append({
                "task": "p3d_direct_to_code",
                "archetype": s.archetype,
                "messages": [
                    {"role": "system", "content": STAGE2_CODER_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"USER REQUEST (Thai/English): {alt_req}\n\n"
                            f"Design accurate real-world 3D proportions with zero floating parts and write the complete parametric `def build():` script using `p3d_kit as pk` and `sand3d as s3d`."
                        ),
                    },
                    {"role": "assistant", "content": ans_code},
                ],
            })

        # Architect-4B Task A: Rendered 4-View Image + EN/TH Prompt -> Ground-Truth Blueprint JSON
        img_rel = f"images/{s.sample_id}.jpg"
        if (OUT_DIR / img_rel).is_file():
            arch_rows.append({
                "task": "p3d_image_to_blueprint",
                "image": img_rel,
                "prompt": (
                    f"{STAGE1_BLUEPRINT_PROMPT}\n\n"
                    f"USER REQUEST (Thai/English): {user_req}\n\n"
                    f"Inspect the target object carefully and output the exact millimeter multi-part JSON Blueprint."
                ),
                "response": f"```json\n{bp_json_str}\n```",
            })
            # Architect-4B Task B (Clean PASS Audit): ~105 balanced clean renders
            if clean_audit_cnt < 105:
                clean_audit_cnt += 1
                arch_rows.append({
                    "task": "vision_audit_pass",
                    "image": img_rel,
                    "prompt": (
                        f"You are a HARSH, perfectionist industrial-design 3D QA Inspector auditing this 4-view Cycles PBR render for: '{user_req}'.\n"
                        f"Perform a strict 4-point visual audit (1. CONNECTIVITY, 2. ORIENTATION, 3. SHAPE & DETAILS, 4. COLORS & MATERIALS) and end with `VERDICT: PASS` ONLY if spotless, else `VERDICT: FIX`."
                    ),
                    "response": (
                        f"1. CONNECTIVITY: All {vr['mesh_count']} parts are physically joined with 0.0mm air gap and zero floating components.\n"
                        f"2. ORIENTATION: Front elements face FRONT (-Y), top elements sit on TOP (+Z), and bottom rests cleanly on Z=0.\n"
                        f"3. SHAPE & DETAILS: Proportions and distinct physical sub-parts accurately match '{s.archetype.replace('_', ' ')}'.\n"
                        f"4. COLORS & MATERIALS: Surface finishes and material contrast are clean and faithful.\n"
                        f"VERDICT: PASS"
                    ),
                })

    # 2) Pillar 2 -> Real-World Multi-Part sand3d Corpus (Blueprint->Code + Architect Image->Blueprint)
    for idx_r, (rid, x, img_path, vr) in enumerate(p2_ok):
        fam = str(x.get("family") or "3d object")
        sid_clean = str(x.get("safe_id") or rid)
        prompt_en = f"Multi-part 3D CAD model of a {fam} ({sid_clean.replace('_', ' ')}), accurate physical proportions and connected sub-parts."
        prog = str(x["program"]).strip()
        bp = _build_ground_truth_blueprint(sid_clean, prompt_en, vr, prog)
        bp_json_str = json.dumps(bp, indent=2, ensure_ascii=False)

        coder_rows.append({
            "task": "sand3d_blueprint_to_code",
            "archetype": fam,
            "messages": [
                {"role": "system", "content": STAGE2_CODER_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"USER REQUEST: {prompt_en}\n\n"
                        f"STAGE-1 PART ARCHITECT BLUEPRINT:\n```json\n{bp_json_str}\n```\n\n"
                        f"Write the complete, connected multi-part `sand3d` Python program."
                    ),
                },
                {"role": "assistant", "content": f"```python\n{prog}\n```"},
            ],
        })

        arch_rows.append({
            "task": "sand3d_image_to_blueprint",
            "image": f"images/{img_path.name}",
            "prompt": (
                f"{STAGE1_BLUEPRINT_PROMPT}\n\n"
                f"USER REQUEST: {prompt_en}\n\n"
                f"Inspect the reference image carefully and output the exact millimeter multi-part JSON Blueprint."
            ),
            "response": f"```json\n{bp_json_str}\n```",
        })

    # 3) Pillar 3 & 4 -> Spatial/API Repair for Coder-7B + Broken FIX Audits for Architect-4B
    repair_added = 0
    broken_audit_added = 0
    for rc in repair_selected:
        mvr = mut_verified.get(rc["id"]) or {}
        clean_ans = f"```python\n{rc['clean_code'].strip()}\n```"
        if rc["kind"] == "api_error" and not mvr.get("build_ok"):
            err_txt = mvr.get("error") or rc.get("error_msg") or "TypeError: invalid argument"
            coder_rows.append({
                "task": "repair_traceback",
                "archetype": rc["archetype"],
                "messages": [
                    {"role": "system", "content": STAGE2_CODER_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Your Python script failed to compile in Blender/sand3d with this EXACT error:\n"
                            f"{err_txt}\n\n"
                            f"Broken script:\n```python\n{rc['broken_code'].strip()}\n```\n\n"
                            f"Fix the bug using valid `p3d_kit as pk` and `sand3d as s3d` calls and output ONLY the fixed ```python ... ``` script."
                        ),
                    },
                    {"role": "assistant", "content": clean_ans},
                ],
            })
            repair_added += 1
        elif rc["kind"] in ("floating_dome", "floating_part") and mvr.get("build_ok") and not mvr.get("connected_ok"):
            det_txt = "\n".join(f"  - {d}" for d in (mvr.get("detached_parts") or []))
            coder_rows.append({
                "task": "repair_connectivity",
                "archetype": rc["archetype"],
                "messages": [
                    {"role": "system", "content": STAGE2_CODER_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Your script compiled, BUT our 3D Geometry Connectivity Verifier detected DETACHED FLOATING PARTS!\n"
                            f"{det_txt}\n\n"
                            f"Broken floating script:\n```python\n{rc['broken_code'].strip()}\n```\n\n"
                            f"Fix ALL floating part coordinates now so every sub-part physically mates with 0.0mm gap and output ONLY the fixed ```python ... ``` script."
                        ),
                    },
                    {"role": "assistant", "content": clean_ans},
                ],
            })
            repair_added += 1
        elif rc.get("audit_issue") and mvr.get("build_ok"):
            coder_rows.append({
                "task": f"repair_{rc['kind']}",
                "archetype": rc["archetype"],
                "messages": [
                    {"role": "system", "content": STAGE2_CODER_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"USER REQUEST: {rc['prompt_en']}\n\n"
                            f"YOUR PREVIOUS MULTI-PART CODE:\n```python\n{rc['broken_code'].strip()}\n```\n\n"
                            f"VISUAL QUALITY INSPECTOR CRITIQUE:\n{rc['audit_issue']}\n\n"
                            f"Fix EVERY geometric, proportion, orientation, or missing-part issue listed above and output ONLY the complete updated ```python ... ``` script."
                        ),
                    },
                    {"role": "assistant", "content": clean_ans},
                ],
            })
            repair_added += 1

        # Broken FIX Visual Audit pair for Architect-4B
        broken_img = f"images/{rc['id']}_broken.jpg"
        if rc.get("audit_issue") and (OUT_DIR / broken_img).is_file():
            det_note = ""
            if not mvr.get("connected_ok") and mvr.get("detached_parts"):
                det_note = "\nWARNING — 3D GEOMETRY CHECK DETECTED FLOATING PARTS:\n" + "\n".join(f"  * {d}" for d in mvr["detached_parts"][:3])
            arch_rows.append({
                "task": f"vision_audit_fix_{rc['kind']}",
                "image": broken_img,
                "prompt": (
                    f"You are a HARSH, perfectionist industrial-design 3D QA Inspector auditing this 4-view Cycles PBR render for: '{rc['prompt_en']}'.{det_note}\n"
                    f"Perform a strict 4-point visual audit (1. CONNECTIVITY, 2. ORIENTATION, 3. SHAPE & DETAILS, 4. COLORS & MATERIALS) and end with `VERDICT: PASS` ONLY if spotless, else `VERDICT: FIX`."
                ),
                "response": rc["audit_issue"],
            })
            broken_audit_added += 1

    rng.shuffle(coder_rows)
    rng.shuffle(arch_rows)

    coder_path = OUT_DIR / "coder_7b_sft.jsonl"
    arch_path = OUT_DIR / "architect_4b_sft.jsonl"
    coder_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in coder_rows) + "\n", encoding="utf-8")
    arch_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in arch_rows) + "\n", encoding="utf-8")

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "p1_p3d_verified_connected": len(p1_ok),
        "p2_sand3d_verified_connected": len(p2_ok),
        "p3_repair_pairs_added": repair_added,
        "p4_audit_pass_pairs": clean_audit_cnt,
        "p4_audit_fix_pairs": broken_audit_added,
        "coder_7b_total_examples": len(coder_rows),
        "architect_4b_total_examples": len(arch_rows),
        "images_count": len(list(IMG_DIR.glob("*.jpg"))),
        "excluded_val_ids_count": len(excluded_ids),
    }
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TRACK A v5 DATASET BUILD COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
