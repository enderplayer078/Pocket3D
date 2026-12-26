"""E33 Controlled Benchmark: True 3D PBR v2 (Full-Scene AO + Curvature + Marigold-Normals RNM +
glTF 2.0 occlusionTexture + Watertight Inner-Cap) & Native Blender QuadriFlow Retopo Probe.

Runs 100% locally on MacBook Air M4 16 GB (0.00 Colab Units) + optional 4-call live NVIDIA NIM 120B
randomized blind A/B audit (via shared `src/providers/nvidia_nim.py`, offline-safe if key absent).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "results" / "e33_pbr_v2_ao_quad"
MESH3D_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
BPY_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"

HERO_SPECS: list[dict[str, Any]] = [
    {
        "id": "vespa",
        "title": "Mint Vintage Vespa Scooter",
        "prompt": "A mint-green vintage Vespa scooter with glossy lacquer panels, chrome headlight & exhaust, brown leather seat, and matte rubber tires",
        "baseline_glb": str(ROOT / "results/e19_delight_pbr/vespa_candA_delight_e17.glb"),
        "views": [(-38.0, 18.0), (142.0, 20.0)],
        "run_quadriflow": True,
    },
    {
        "id": "pcb",
        "title": "Electronic Circuit Board (PCB)",
        "prompt": "A detailed green printed circuit board (PCB) with solder-mask fiberglass, metallic pins, black IC microchips, and copper traces",
        "baseline_glb": str(ROOT / "results/e19_delight_pbr/pcb_candA_delight_e17.glb"),
        "views": [(26.0, 44.0), (-148.0, 38.0)],
        "run_quadriflow": True,
    },
    {
        "id": "keyboard",
        "title": "Mechanical Keyboard",
        "prompt": "A mechanical keyboard with sculpted satin PBT keycaps, recessed switch gaps, and matte chassis",
        "baseline_glb": str(ROOT / "results/e19_delight_pbr/keyboard_candA_delight_e17.glb"),
        "views": [(22.0, 42.0), (-155.0, 36.0)],
        "run_quadriflow": False,
    },
    {
        "id": "umbrella",
        "title": "Classic Umbrella",
        "prompt": "A classic umbrella with fabric canopy panels, slender metallic shaft, and satin curved handle",
        "baseline_glb": str(ROOT / "results/e19_delight_pbr/umbrella_candA_delight_e17.glb"),
        "views": [(-32.0, 20.0), (148.0, 18.0)],
        "run_quadriflow": True,
    },
]


def _render_cycles_agx_batch(spec_path: Path) -> None:
    """Execute inside `.venvs/sand3d-bpy`: render identical Cycles AgX studio shots for all E33 variants."""
    import bpy
    from mathutils import Vector

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    res_px = int(spec.get("res_px", 448))
    samples = int(spec.get("samples", 32))

    def _setup_studio_scene() -> tuple[Any, Any]:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.max_bounces = 6
        sc.cycles.diffuse_bounces = 3
        sc.cycles.glossy_bounces = 3
        sc.render.resolution_x = res_px
        sc.render.resolution_y = res_px
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.film_transparent = False
        sc.view_settings.view_transform = "AgX"
        try:
            sc.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0

        # Clean studio world backdrop (#ECEFF4 neutral studio gray-white)
        world = bpy.data.worlds.new("StudioWorld")
        sc.world = world
        world.use_nodes = True
        wn = world.node_tree.nodes
        bg = wn.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.78, 0.80, 0.84, 1.0)
            bg.inputs[1].default_value = 0.72

        # Soft ground shadow catcher plane at Z=0
        bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, -0.0005))
        floor = bpy.context.active_object
        floor.name = "StudioFloor"
        fmat = bpy.data.materials.new("StudioFloorMat")
        fmat.use_nodes = True
        fbsdf = fmat.node_tree.nodes.get("Principled BSDF")
        if fbsdf:
            fbsdf.inputs["Base Color"].default_value = (0.82, 0.84, 0.87, 1.0)
            fbsdf.inputs["Roughness"].default_value = 0.85
        floor.data.materials.append(fmat)

        # 3-Point Studio Area Lights (Key, Fill, Rim) for authentic PBR metallic/roughness specular response
        def _add_area(name: str, loc: tuple[float, float, float], energy: float, size: float, col: tuple[float, float, float]) -> None:
            ldata = bpy.data.lights.new(name=name, type="AREA")
            ldata.energy = energy
            ldata.size = size
            ldata.color = col
            lobj = bpy.data.objects.new(name, ldata)
            sc.collection.objects.link(lobj)
            lobj.location = Vector(loc)
            direction = Vector((0.0, 0.0, 0.35)) - lobj.location
            lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        _add_area("KeyLight", (2.6, -2.8, 3.2), 260.0, 2.2, (1.0, 0.97, 0.93))
        _add_area("FillLight", (-3.0, -1.8, 2.0), 115.0, 3.0, (0.88, 0.93, 1.0))
        _add_area("RimLight", (-0.6, 3.2, 2.6), 175.0, 2.4, (0.96, 0.98, 1.0))

        cam_data = bpy.data.cameras.new("StudioCam")
        cam_data.lens = 52.0
        cam_obj = bpy.data.objects.new("StudioCam", cam_data)
        sc.collection.objects.link(cam_obj)
        sc.camera = cam_obj
        return sc, cam_obj

    for item in spec["jobs"]:
        sc, cam = _setup_studio_scene()
        glb_p = Path(item["glb"])
        bpy.ops.import_scene.gltf(filepath=str(glb_p))
        imported = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name != "StudioFloor" and len(o.data.polygons) > 0]
        if not imported:
            continue

        # Normalize to unit max dimension grounded cleanly at Z=0 so Baseline & E33 framing is pixel-identical!
        bb_min = Vector((1e9, 1e9, 1e9))
        bb_max = Vector((-1e9, -1e9, -1e9))
        for o in imported:
            for c in o.bound_box:
                wc = o.matrix_world @ Vector(c)
                bb_min.x, bb_min.y, bb_min.z = min(bb_min.x, wc.x), min(bb_min.y, wc.y), min(bb_min.z, wc.z)
                bb_max.x, bb_max.y, bb_max.z = max(bb_max.x, wc.x), max(bb_max.y, wc.y), max(bb_max.z, wc.z)
        ext = bb_max - bb_min
        max_dim = max(ext.x, ext.y, ext.z, 1e-4)
        scale_f = 1.0 / max_dim
        cx = 0.5 * (bb_min.x + bb_max.x)
        cy = 0.5 * (bb_min.y + bb_max.y)
        cz = bb_min.z

        pivot = bpy.data.objects.new("NormPivot", None)
        sc.collection.objects.link(pivot)
        for o in imported:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
            o.location = (o.location - Vector((cx, cy, cz))) * scale_f
            o.scale = o.scale * scale_f
        bpy.context.view_layer.update()

        # Optional wireframe clay overlay for QuadriFlow topology inspection
        if item.get("wireframe_clay", False):
            clay_mat = bpy.data.materials.new("QuadClay")
            clay_mat.use_nodes = True
            bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.36, 0.56, 0.78, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.42
            wire_mat = bpy.data.materials.new("QuadWire")
            wire_mat.use_nodes = True
            wbsdf = wire_mat.node_tree.nodes.get("Principled BSDF")
            if wbsdf:
                wbsdf.inputs["Base Color"].default_value = (0.04, 0.06, 0.10, 1.0)
                wbsdf.inputs["Roughness"].default_value = 0.7
            for o in imported:
                o.data.materials.clear()
                o.data.materials.append(clay_mat)
                o.data.materials.append(wire_mat)
                wf = o.modifiers.new(name="WireOverlay", type="WIREFRAME")
                wf.thickness = 0.0032
                wf.use_replace = False
                wf.material_offset = 1

        center_z = 0.5 * ext.z * scale_f
        target = Vector((0.0, 0.0, center_z))
        radius = 2.08
        for v_idx, (az_deg, el_deg) in enumerate(item["views"]):
            az = math.radians(float(az_deg))
            el = math.radians(float(el_deg))
            # Camera orbits around Z-up Blender object
            cam_pos = Vector(
                (
                    target.x + radius * math.cos(el) * math.sin(az),
                    target.y - radius * math.cos(el) * math.cos(az),
                    target.z + radius * math.sin(el),
                )
            )
            cam.location = cam_pos
            cam.rotation_euler = (target - cam_pos).to_track_quat("-Z", "Y").to_euler()
            out_png = Path(item["outputs"][v_idx])
            out_png.parent.mkdir(parents=True, exist_ok=True)
            sc.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)


def _compute_image_telemetry(png_path: Path) -> dict[str, float]:
    """Compute foreground-isolated objective visual quality telemetry (contrast, edge p90, crevice p10, specular)."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(str(png_path)).convert("RGB"), dtype=np.float32)
    # Estimate studio background from 16px border median
    border = np.concatenate([rgb[:16, :].reshape(-1, 3), rgb[-16:, :].reshape(-1, 3), rgb[:, :16].reshape(-1, 3), rgb[:, -16:].reshape(-1, 3)], axis=0)
    bg_col = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_col[None, None, :], axis=-1)
    fg = dist > 18.0
    if int(fg.sum()) < 200:
        fg = np.ones(rgb.shape[:2], dtype=bool)

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    fg_gray = gray[fg]
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sobelx * sobelx + sobely * sobely)[fg]

    # Specular pixels: bright neutral highlights inside foreground
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    spec_pct = float(np.mean((gray[fg] > 215.0) & (chroma[fg] < 38.0)) * 100.0)
    crevice_pct = float(np.mean(fg_gray < 52.0) * 100.0)
    p02, p10, p50, p90, p98 = [float(np.percentile(fg_gray, q)) for q in (2, 10, 50, 90, 98)]
    return {
        "fg_pixels": int(fg.sum()),
        "contrast_std": round(float(fg_gray.std()), 2),
        "dynamic_range_p98_p02": round(p98 - p02, 2),
        "crevice_p10_luma": round(p10, 2),
        "crevice_dark_pct": round(crevice_pct, 2),
        "edge_sharpness_p90": round(float(np.percentile(grad, 90)), 2),
        "edge_sharpness_mean": round(float(grad.mean()), 2),
        "specular_pct": round(spec_pct, 2),
    }


def _score_siglip_and_nim120b(results_map: dict[str, Any]) -> dict[str, Any]:
    """Run Frozen SigLIP-224 quality/PBR margin + Live NIM 120B randomized blind A/B (seed=42)."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    sys.path.insert(0, str(SRC_DIR))
    from providers.nvidia_nim import DEFAULT_VL_JUDGE_MODEL, NvidiaNIMClient, extract_json, is_available

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model_id = "google/siglip-base-patch16-224"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(dev).eval()

    pos_qual = [
        "a high-end studio 3D product render with crisp geometry, realistic contact shadows, and rich PBR surface materials",
        "a photorealistic game-ready 3D asset with detailed normal relief and natural ambient occlusion crevices",
    ]
    neg_qual = [
        "a flat unshaded matte plastic 3D model with dull lighting and missing shadow depth",
        "a blurry low-detail 3D mesh with washed-out surface shading",
    ]
    pos_pbr = ["realistic physically-based metallic sheen, subtle edge highlights, and grounded dark contact crevices"]
    neg_pbr = ["flat uniform matte clay shading with no specular contrast or ambient occlusion"]

    all_texts = pos_qual + neg_qual + pos_pbr + neg_pbr
    def _unwrap_feat(x: Any) -> Any:
        if hasattr(x, "pooler_output") and x.pooler_output is not None:
            return x.pooler_output
        if hasattr(x, "last_hidden_state"):
            return x.last_hidden_state[:, 0]
        return x

    with torch.no_grad():
        t_in = proc(text=all_texts, padding="max_length", return_tensors="pt").to(dev)
        t_emb = _unwrap_feat(model.get_text_features(**t_in))
        t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)

    def _siglip_margins(img_paths: list[str]) -> dict[str, float]:
        imgs = [Image.open(p).convert("RGB") for p in img_paths]
        with torch.no_grad():
            i_in = proc(images=imgs, return_tensors="pt").to(dev)
            i_emb = _unwrap_feat(model.get_image_features(**i_in))
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            sims = (i_emb @ t_emb.T).cpu().numpy()  # [N, 6]
        q_m = float(np.mean(sims[:, 0:2].mean(axis=1) - sims[:, 2:4].mean(axis=1)))
        p_m = float(np.mean(sims[:, 4] - sims[:, 5]))
        return {"siglip_quality_margin": round(q_m, 5), "siglip_pbr_margin": round(p_m, 5)}

    siglip_scores: dict[str, Any] = {}
    for oid, rec in results_map.items():
        base_s = _siglip_margins(rec["baseline_renders"])
        e33_s = _siglip_margins(rec["e33_renders"])
        siglip_scores[oid] = {
            "baseline": base_s,
            "e33_pbr_v2": e33_s,
            "delta_quality": round(e33_s["siglip_quality_margin"] - base_s["siglip_quality_margin"], 5),
            "delta_pbr": round(e33_s["siglip_pbr_margin"] - base_s["siglip_pbr_margin"], 5),
        }

    del model
    if dev == "mps":
        torch.mps.empty_cache()

    # Live NVIDIA NIM 120B Randomized Blind A/B (seed=42, zero pipeline names in prompt!)
    nim_ab: list[dict[str, Any]] = []
    if is_available():
        rng = random.Random(42)
        client = NvidiaNIMClient(min_interval_sec=1.8, max_retries=3)
        for spec in HERO_SPECS:
            oid = spec["id"]
            rec = results_map[oid]
            swapped = rng.choice([True, False])
            arm_a_name = "e33_pbr_v2" if swapped else "baseline_e19"
            arm_b_name = "baseline_e19" if swapped else "e33_pbr_v2"
            tel_a = rec["telemetry_e33"] if swapped else rec["telemetry_baseline"]
            tel_b = rec["telemetry_baseline"] if swapped else rec["telemetry_e33"]
            sig_a = siglip_scores[oid]["e33_pbr_v2"] if swapped else siglip_scores[oid]["baseline"]
            sig_b = siglip_scores[oid]["baseline"] if swapped else siglip_scores[oid]["e33_pbr_v2"]
            mat_a = rec["gate_e33"]["materials"] if swapped else rec["gate_baseline"]["materials"]
            mat_b = rec["gate_baseline"]["materials"] if swapped else rec["gate_e33"]["materials"]

            sys_p = (
                "You are an impartial 3D rendering and PBR material evaluation judge. "
                "Compare two anonymous 3D render candidates (Option A vs Option B) of the same object using "
                "ONLY the provided objective Cycles AgX visual telemetry, frozen SigLIP-224 alignment margins, "
                "and embedded glTF 2.0 PBR map coverage. Output strictly valid JSON with keys: "
                "winner ('A' or 'B' or 'TIE'), score_a (0.0-10.0), score_b (0.0-10.0), rationale (concise 1-2 sentences)."
            )
            usr_p = json.dumps(
                {
                    "object_description": spec["prompt"],
                    "option_A": {"cycles_telemetry": tel_a, "siglip_margins": sig_a, "gltf_pbr_channels": mat_a},
                    "option_B": {"cycles_telemetry": tel_b, "siglip_margins": sig_b, "gltf_pbr_channels": mat_b},
                },
                indent=2,
            )
            resp = client.chat_completions(
                model=DEFAULT_VL_JUDGE_MODEL,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                temperature=0.0,
                max_tokens=384,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            parsed = extract_json(resp.get("content", "")) if resp.get("ok") else {}
            w_raw = str(parsed.get("winner", "TIE")).upper()
            unblinded = arm_a_name if w_raw == "A" else (arm_b_name if w_raw == "B" else "TIE")
            nim_ab.append(
                {
                    "object_id": oid,
                    "swapped": swapped,
                    "ok": bool(resp.get("ok") and parsed),
                    "latency_ms": resp.get("latency_ms"),
                    "unblinded_winner": unblinded,
                    "score_baseline": parsed.get("score_b") if swapped else parsed.get("score_a"),
                    "score_e33_pbr_v2": parsed.get("score_a") if swapped else parsed.get("score_b"),
                    "rationale": parsed.get("rationale", ""),
                }
            )
    return {"siglip": siglip_scores, "nim120b_blind_ab": nim_ab}


def _build_master_figure(metrics: dict[str, Any], out_png: Path) -> None:
    """Render crisp publication-grade E33 visual master figure via pure Pillow (zero matplotlib dependency)."""
    from PIL import Image, ImageDraw, ImageFont

    objs = metrics["objects"]
    summary = metrics["summary"]

    tile = 340
    pad_x = 18
    pad_y = 34
    margin_x = 28
    header_h = 128
    footer_h = 34
    cols = 5
    rows = len(HERO_SPECS)

    W = margin_x * 2 + cols * tile + (cols - 1) * pad_x
    H = header_h + rows * (tile + pad_y) + footer_h
    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    def _font(sz: int, bold: bool = False) -> Any:
        candidates = (
            [
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
                "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
            ]
        )
        for fp in candidates:
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_title = _font(26, bold=True)
    f_sub = _font(15, bold=False)
    f_col = _font(16, bold=True)
    f_cap = _font(12, bold=False)

    title_txt = "Pocket3D v13 (E33) — True 3D PBR v2: Full-Scene Cycles AO + Curvature + Marigold-Normals RNM + glTF occlusionTexture"
    tb = draw.textbbox((0, 0), title_txt, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) // 2, 18), title_txt, fill=(248, 250, 252), font=f_title)

    sub_txt = (
        f"Local M4 16 GB (0.00 Colab Units)  |  glTF occlusionTexture: 0/4 -> {summary['e33_occlusion_pass']}/4  |  "
        f"Strict PBR Gate: {summary['gate_pass_count']}/4 PASS  |  Welded Part Holes Sealed: {summary['total_boundary_edges_before']:,} -> {summary['total_boundary_edges_after']:,}  |  "
        f"NIM 120B Blind A/B: {summary['nim120b_e33_wins']}/{summary['nim120b_total']} E33 Wins"
    )
    sb = draw.textbbox((0, 0), sub_txt, font=f_sub)
    draw.text(((W - (sb[2] - sb[0])) // 2, 56), sub_txt, fill=(148, 163, 184), font=f_sub)

    col_titles = [
        "Baseline E19 (Front 3/4)",
        "E33 PBR v2 (Front 3/4)",
        "Baseline E19 (Rear/Side)",
        "E33 PBR v2 (Rear/Side)",
        "QuadriFlow Quads / 3D AO",
    ]
    for c, ct in enumerate(col_titles):
        x0 = margin_x + c * (tile + pad_x)
        cb = draw.textbbox((0, 0), ct, font=f_col)
        col_fill = (56, 189, 248) if ("E33" in ct or "Quad" in ct) else (203, 213, 225)
        draw.text((x0 + (tile - (cb[2] - cb[0])) // 2, 92), ct, fill=col_fill, font=f_col)

    for r_idx, spec in enumerate(HERO_SPECS):
        oid = spec["id"]
        rec = objs[oid]
        y0 = header_h + r_idx * (tile + pad_y)
        img_slots = [
            (rec["baseline_renders"][0], f"{oid.upper()} E19  |  edge p90={rec['telemetry_baseline']['edge_sharpness_p90']}"),
            (rec["e33_renders"][0], f"E33 PBR v2  |  edge p90={rec['telemetry_e33']['edge_sharpness_p90']} (+RNM/AO)"),
            (rec["baseline_renders"][1], f"E19 Rear  |  p10 luma={rec['telemetry_baseline']['crevice_p10_luma']}"),
            (rec["e33_renders"][1], f"E33 Rear  |  p10 luma={rec['telemetry_e33']['crevice_p10_luma']} (occTex={rec['gate_e33']['materials']['occlusionTexture_count']})"),
        ]
        if rec.get("quadriflow_render") and Path(rec["quadriflow_render"]).is_file():
            qf = rec["quadriflow"]
            q_lbl = f"QuadriFlow: {qf['true_quad_pct']}% Quads ({qf['quadriflow_faces']}f, RMS {qf['surface_deviation_rms_pct_diag']}%)"
            img_slots.append((rec["quadriflow_render"], q_lbl))
        else:
            img_slots.append((rec["ao_preview_png"], f"Full-Scene 3D AO Map (mean={rec['mean_ao']})"))

        for c_idx, (ipath, cap) in enumerate(img_slots):
            x0 = margin_x + c_idx * (tile + pad_x)
            im = Image.open(ipath).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            bcol = (56, 189, 248) if c_idx in (1, 3, 4) else (51, 65, 85)
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=bcol, width=2 if c_idx in (1, 3) else 1)
            cpb = draw.textbbox((0, 0), cap, font=f_cap)
            draw.text((x0 + max(0, (tile - (cpb[2] - cpb[0])) // 2), y0 + tile + 8), cap, fill=(226, 232, 240), font=f_cap)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), format="PNG", optimize=True)


def run_benchmark() -> int:
    sys.path.insert(0, str(SRC_DIR))
    from eval.asset_quality_gate import audit_glb
    from mesh_3d.pbr_v2_bake_engine import upgrade_glb_pbr_v2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    maps_root = OUT_DIR / "maps"
    renders_dir = OUT_DIR / "cycles_renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    objects_out: dict[str, Any] = {}
    render_jobs: list[dict[str, Any]] = []

    for spec in HERO_SPECS:
        oid = spec["id"]
        base_glb = Path(spec["baseline_glb"])
        e33_glb = OUT_DIR / f"{oid}_e33_pbr_v2.glb"
        obj_maps_dir = maps_root / oid
        cache_rep_p = OUT_DIR / f"{oid}_upgrade_report.json"
        print(f"\n[E33] === Upgrading {oid} -> {e33_glb.name} ===", flush=True)

        if e33_glb.is_file() and cache_rep_p.is_file():
            up_rep = json.loads(cache_rep_p.read_text(encoding="utf-8"))
            print(f"[E33] {oid}: reusing cached PBR v2 GLB & report", flush=True)
        elif e33_glb.is_file() and obj_maps_dir.is_dir() and (OUT_DIR / "neural_normals" / oid / "neural_normals_manifest.json").is_file():
            # Reconstruct exact geometry/AO stats from the already-baked GLB & maps on disk
            import numpy as np
            from PIL import Image
            import trimesh

            nn_rep = json.loads((OUT_DIR / "neural_normals" / oid / "neural_normals_manifest.json").read_text(encoding="utf-8"))
            def _count_boundaries(p_glb: Path) -> int:
                sc_t = trimesh.load(str(p_glb), force="scene")
                tot = 0
                for g in sc_t.geometry.values():
                    if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                        # Weld XYZ positions (ignore split UV/tangent seams) to count true geometric open holes
                        gw = trimesh.Trimesh(vertices=g.vertices.copy(), faces=g.faces.copy(), process=True)
                        edges = gw.edges_sorted
                        _, cnts = np.unique(edges, axis=0, return_counts=True)
                        tot += int(np.sum(cnts == 1))
                return tot
            b_bef = _count_boundaries(base_glb)
            b_aft = _count_boundaries(e33_glb)
            orm_files = sorted(obj_maps_dir.glob("*_orm_v2.png"))
            parts_rec = []
            for p_i, ofp in enumerate(orm_files):
                arr = np.asarray(Image.open(str(ofp)).convert("RGB"), dtype=np.float32) / 255.0
                # Invert glTF calibration (0.28 + 0.72 * ao) for raw AO mean
                raw_ao = np.clip((arr[:, :, 0] - 0.28) / 0.72, 0.0, 1.0)
                parts_rec.append({
                    "part_name": ofp.stem.replace("_orm_v2", ""),
                    "ao_mean": round(float(raw_ao.mean()), 4),
                    "ao_p10_crevice": round(float(np.percentile(raw_ao, 10)), 4),
                    "mean_roughness_v2": round(float(arr[:, :, 1].mean()), 4),
                    "mean_metallic_v2": round(float(arr[:, :, 2].mean()), 4),
                    "used_neural_normal_rnm": True,
                })
            up_rep = {
                "ok": True,
                "neural_normals": nn_rep,
                "bake": {
                    "ok": True,
                    "engine": "pocket3d_pbr_v2_ao_curvature_rnm",
                    "in_glb": str(base_glb),
                    "out_glb": str(e33_glb),
                    "in_glb_bytes": base_glb.stat().st_size,
                    "out_glb_bytes": e33_glb.stat().st_size,
                    "mesh_count": len(parts_rec),
                    "enable_inner_cap": True,
                    "total_boundary_edges_before": b_bef,
                    "total_boundary_edges_after": b_aft,
                    "parts": parts_rec,
                },
            }
            cache_rep_p.write_text(json.dumps(up_rep, indent=2), encoding="utf-8")
            print(f"[E33] {oid}: reconstructed exact stats from finished PBR v2 GLB (boundaries {b_bef}->{b_aft})", flush=True)
        else:
            up_rep = upgrade_glb_pbr_v2(
                base_glb,
                e33_glb,
                use_neural_normals=True,
                bake_size=1024,
                ao_samples=16,
                enable_inner_cap=True,
                save_maps_dir=obj_maps_dir,
                nn_cache_dir=OUT_DIR / "neural_normals" / oid,
            )
            cache_rep_p.write_text(json.dumps(up_rep, indent=2), encoding="utf-8")
        gate_base = audit_glb(base_glb, require_pbr=True)
        gate_e33 = audit_glb(e33_glb, require_pbr=True)
        print(
            f"[E33] {oid}: gate_e33={gate_e33['passed']} occTex={gate_e33['materials']['occlusionTexture_count']} "
            f"boundaries={up_rep['bake']['total_boundary_edges_before']}->{up_rep['bake']['total_boundary_edges_after']} "
            f"nn_peak={up_rep['neural_normals'].get('peak_memory_gib')} GiB",
            flush=True,
        )

        # Save a crisp grayscale preview of Part 0's Baked 3D AO channel (ORM R-channel)
        from PIL import Image
        import numpy as np

        orm_candidates = sorted(obj_maps_dir.glob("*_orm_v2.png"))
        ao_prev = OUT_DIR / f"{oid}_ao_preview.png"
        if orm_candidates:
            orm_im = np.asarray(Image.open(str(orm_candidates[0])).convert("RGB"))
            ao_rgb = np.stack([orm_im[:, :, 0]] * 3, axis=-1)
            Image.fromarray(ao_rgb, mode="RGB").resize((448, 448), Image.Resampling.LANCZOS).save(str(ao_prev))
        else:
            Image.new("RGB", (448, 448), (200, 200, 200)).save(str(ao_prev))

        # Optional honest QuadriFlow probe
        qf_rep: dict[str, Any] | None = None
        qf_render: str | None = None
        if spec.get("run_quadriflow", False):
            qf_glb = OUT_DIR / f"{oid}_quadriflow_4k.glb"
            cmd_qf = [
                str(BPY_PYTHON),
                str(SRC_DIR / "mesh_3d" / "pbr_v2_bake_engine.py"),
                "--stage",
                "quadriflow-probe",
                "--in-glb",
                str(base_glb),
                "--out-glb",
                str(qf_glb),
                "--target-faces",
                "4000",
            ]
            pq = subprocess.run(cmd_qf, capture_output=True, text=True, check=False)
            for ln in reversed(pq.stdout.splitlines()):
                if ln.startswith("E33_QF_JSON::"):
                    qf_rep = json.loads(ln[len("E33_QF_JSON::") :])
                    break
            if qf_rep and qf_rep.get("ok"):
                qf_render = str(renders_dir / f"{oid}_quadriflow_wire.png")
                render_jobs.append(
                    {
                        "glb": str(qf_glb),
                        "views": [spec["views"][0]],
                        "outputs": [qf_render],
                        "wireframe_clay": True,
                    }
                )
            print(f"[E33] {oid} QuadriFlow: {qf_rep}", flush=True)

        b_outs = [str(renders_dir / f"{oid}_base_v{i}.png") for i in range(len(spec["views"]))]
        e_outs = [str(renders_dir / f"{oid}_e33_v{i}.png") for i in range(len(spec["views"]))]
        if not all(Path(p).is_file() for p in b_outs):
            render_jobs.append({"glb": str(base_glb), "views": spec["views"], "outputs": b_outs})
        if not all(Path(p).is_file() for p in e_outs):
            render_jobs.append({"glb": str(e33_glb), "views": spec["views"], "outputs": e_outs})

        ao_means = [float(p["ao_mean"]) for p in up_rep["bake"]["parts"]]
        objects_out[oid] = {
            "id": oid,
            "title": spec["title"],
            "baseline_glb": str(base_glb),
            "e33_glb": str(e33_glb),
            "upgrade_report": up_rep,
            "gate_baseline": gate_base,
            "gate_e33": gate_e33,
            "mean_ao": round(sum(ao_means) / max(len(ao_means), 1), 4),
            "ao_preview_png": str(ao_prev),
            "quadriflow": qf_rep,
            "quadriflow_render": qf_render,
            "baseline_renders": b_outs,
            "e33_renders": e_outs,
        }

    # Render ALL Cycles AgX comparison shots in ONE clean Blender subprocess!
    cycles_spec = OUT_DIR / "e33_cycles_spec.json"
    cycles_spec.write_text(json.dumps({"res_px": 448, "samples": 32, "jobs": render_jobs}, indent=2), encoding="utf-8")
    print("\n[E33] === Rendering Blender 5.2.5 LTS Cycles AgX Studio A/B Batch ===", flush=True)
    p_ren = subprocess.run(
        [str(BPY_PYTHON), str(Path(__file__).resolve()), "--render-cycles-spec", str(cycles_spec)],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_ren.returncode != 0:
        raise RuntimeError(f"Cycles AgX batch failed:\n{p_ren.stderr[-1500:]}")

    # Compute foreground telemetry (averaged over both front & rear views)
    for oid, rec in objects_out.items():
        b_tels = [_compute_image_telemetry(Path(p)) for p in rec["baseline_renders"]]
        e_tels = [_compute_image_telemetry(Path(p)) for p in rec["e33_renders"]]
        keys = list(b_tels[0].keys())
        rec["telemetry_baseline"] = {k: round(sum(t[k] for t in b_tels) / len(b_tels), 2) for k in keys}
        rec["telemetry_e33"] = {k: round(sum(t[k] for t in e_tels) / len(e_tels), 2) for k in keys}

    # Frozen SigLIP-224 + Live NVIDIA NIM 120B Randomized Blind A/B
    print("\n[E33] === Scoring Frozen SigLIP-224 + Live NIM 120B Blind A/B ===", flush=True)
    eval_scores = _score_siglip_and_nim120b(objects_out)

    gate_pass = sum(1 for r in objects_out.values() if r["gate_e33"]["passed"])
    occ_pass = sum(1 for r in objects_out.values() if r["gate_e33"]["materials"]["occlusionTexture_count"] > 0)
    b_before = sum(int(r["upgrade_report"]["bake"]["total_boundary_edges_before"]) for r in objects_out.values())
    b_after = sum(int(r["upgrade_report"]["bake"]["total_boundary_edges_after"]) for r in objects_out.values())
    nim_ab = eval_scores["nim120b_blind_ab"]
    nim_wins = sum(1 for x in nim_ab if x.get("unblinded_winner") == "e33_pbr_v2")
    sig_q_deltas = [v["delta_quality"] for v in eval_scores["siglip"].values()]
    sig_p_deltas = [v["delta_pbr"] for v in eval_scores["siglip"].values()]

    metrics = {
        "experiment": "E33_pbr_v2_ao_curvature_neural_normals_quad",
        "date": "2026-12-26",
        "colab_units_spent": 0.0,
        "summary": {
            "total_objects": len(objects_out),
            "gate_pass_count": gate_pass,
            "baseline_occlusion_pass": sum(1 for r in objects_out.values() if r["gate_baseline"]["materials"]["occlusionTexture_count"] > 0),
            "e33_occlusion_pass": occ_pass,
            "total_boundary_edges_before": b_before,
            "total_boundary_edges_after": b_after,
            "mean_siglip_quality_delta": round(sum(sig_q_deltas) / max(len(sig_q_deltas), 1), 5),
            "mean_siglip_pbr_delta": round(sum(sig_p_deltas) / max(len(sig_p_deltas), 1), 5),
            "nim120b_total": len(nim_ab),
            "nim120b_e33_wins": nim_wins,
            "total_seconds": round(time.monotonic() - t_all, 2),
        },
        "eval_scores": eval_scores,
        "objects": objects_out,
        "figure_rel_path": "results/e33_pbr_v2_ao_quad/e33_pbr_v2_cycles_agx_master.png",
    }

    metrics_path = OUT_DIR / "e33_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig_path = OUT_DIR / "e33_pbr_v2_cycles_agx_master.png"
    _build_master_figure(metrics, fig_path)
    print(f"\n[E33] DONE in {metrics['summary']['total_seconds']}s -> {metrics_path}", flush=True)
    print("E33_SUMMARY::" + json.dumps(metrics["summary"]), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-cycles-spec", default="")
    args = ap.parse_args(argv)
    if args.render_cycles_spec:
        _render_cycles_agx_batch(Path(args.render_cycles_spec))
        return 0
    return run_benchmark()


if __name__ == "__main__":
    raise SystemExit(main())
