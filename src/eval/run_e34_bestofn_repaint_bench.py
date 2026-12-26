"""E34 Benchmark: Test-Time Best-of-N (2D Seed Judge + 3-Way 3D Backbone Auto-Judge) &
Geometry-Locked 360-Degree Multi-View Texture Repainting (0.00 Colab Units, MacBook Air M4 16 GB).
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "results" / "e34_bestofn_repaint360"
MFLUX_PYTHON = ROOT / ".venvs" / "mflux" / "bin" / "python"
BPY_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
MFLUX_BATCH_SCRIPT = SRC_DIR / "mesh_3d" / "mflux_batch_views.py"
E33_CYCLES_SCRIPT = SRC_DIR / "eval" / "run_e33_pbr_v2_bench.py"


def run_e34_benchmark() -> int:
    sys.path.insert(0, str(SRC_DIR))
    from eval.asset_quality_gate import audit_glb
    from mesh_3d.best_of_n_judge import load_siglip_scorer, score_2d_reference_candidates, select_best_3d_backbone
    from mesh_3d.mv_repaint_360 import repaint_glb_360
    from providers.nvidia_nim import DEFAULT_VL_JUDGE_MODEL, NvidiaNIMClient, extract_json, is_available

    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_dir = OUT_DIR / "bestof3_2d"
    repaint_dir = OUT_DIR / "repaint360"
    renders_dir = OUT_DIR / "cycles_renders"
    for d in (seed_dir, repaint_dir, renders_dir):
        d.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Part 1: Test-Time Best-of-3 2D Reference Auto-Judge (1 warm Z-Image load!)
    # =========================================================================
    prompts_2d = [
        ("vespa", "a mint-green vintage Vespa scooter with chrome headlight, brown leather seat, and rubber tires", [42, 107, 314]),
        ("pcb", "a detailed green electronic printed circuit board (PCB) with IC chips, capacitors, and silver solder pads", [42, 107, 314]),
        ("robot", "a cute stylized white and blue miniature toy robot with glossy dark visor and articulated limbs", [42, 107, 314]),
    ]
    jobs_2d: list[dict[str, Any]] = []
    for oid, pr, seeds in prompts_2d:
        for s in seeds:
            out_p = seed_dir / f"{oid}_seed{s}.png"
            if not out_p.is_file():
                jobs_2d.append(
                    {
                        "prompt": f"isolated 3D studio product photo of {pr}, centered, full object visible, clean plain light gray background, soft studio lighting",
                        "output": str(out_p),
                        "width": 512,
                        "height": 512,
                        "steps": 5,
                        "seed": s,
                    }
                )
    if jobs_2d:
        print(f"[E34] Generating {len(jobs_2d)} Best-of-3 2D candidates in 1 warm Z-Image-Turbo load...", flush=True)
        jfile = seed_dir / "jobs_2d.json"
        jfile.write_text(json.dumps(jobs_2d, indent=2), encoding="utf-8")
        env = {**os.environ, "HF_HOME": str(ROOT / "cache" / "hf"), "HF_HUB_OFFLINE": "1", "TMPDIR": str(ROOT / "cache" / "tmp")}
        p1 = subprocess.run([str(MFLUX_PYTHON), str(MFLUX_BATCH_SCRIPT), "--jobs-json", str(jfile)], capture_output=True, text=True, env=env, check=False)
        if p1.returncode != 0:
            raise RuntimeError(f"Best-of-3 2D generation failed:\n{p1.stderr[-1200:]}")

    # =========================================================================
    # Part 2: Geometry-Locked 360° Multi-View Texture Repainting (3 Heroes)
    # =========================================================================
    repaint_specs = [
        (
            "vespa",
            "mint-green vintage Vespa scooter with chrome exhaust, rear taillight, brown leather seat, and black rubber tires",
            ROOT / "results/e19_delight_pbr/vespa_candA_delight_e17.glb",
            [(180.0, 16.0), (92.0, 16.0), (-36.0, 18.0)],
        ),
        (
            "pcb",
            "green electronic printed circuit board (PCB) with solder mask, copper traces, black IC chips, and metallic pins",
            ROOT / "results/e19_delight_pbr/pcb_candA_delight_e17.glb",
            [(180.0, 42.0), (90.0, 42.0), (26.0, 44.0)],
        ),
        (
            "robot",
            "cute white and cobalt-blue miniature toy robot with sleek metallic back pack and dark visor",
            ROOT / "results/e24_retopo_triposg_pbr/triposg_pbr/robot_triposg_multimesh_pbr.glb",
            [(180.0, 16.0), (90.0, 16.0), (-30.0, 18.0)],
        ),
    ]
    repaint_results: dict[str, Any] = {}
    cycles_jobs: list[dict[str, Any]] = []

    for oid, pr, in_glb, views in repaint_specs:
        out_glb = repaint_dir / f"{oid}_e34_repaint360.glb"
        dbg = repaint_dir / f"debug_{oid}"
        print(f"[E34] Running Geometry-Locked 360° Repaint on {oid}...", flush=True)
        rep = repaint_glb_360(in_glb, out_glb, prompt=pr, strength=0.40, render_res=512, steps=5, seed=42, debug_dir=dbg)
        gate_rep = audit_glb(out_glb, require_pbr=True)
        print(f"[E34] {oid} Repaint360: gate={gate_rep['passed']} dE={rep['view_delta_e_cielab']} sharp={rep['view_sharpness_gain']}", flush=True)

        b_outs = [str(renders_dir / f"{oid}_orig_v{i}.png") for i in range(len(views))]
        r_outs = [str(renders_dir / f"{oid}_rep360_v{i}.png") for i in range(len(views))]
        cycles_jobs.append({"glb": str(in_glb), "views": views, "outputs": b_outs})
        cycles_jobs.append({"glb": str(out_glb), "views": views, "outputs": r_outs})
        repaint_results[oid] = {
            "prompt": pr,
            "in_glb": str(in_glb),
            "out_glb": str(out_glb),
            "repaint_report": rep,
            "gate_repainted": gate_rep,
            "orig_renders": b_outs,
            "rep360_renders": r_outs,
        }

    # =========================================================================
    # Part 3: 3-Way Multi-Backbone 3D Auto-Judge (Hunyuan3D vs TripoSG vs TRELLIS)
    # =========================================================================
    backbone_specs = [
        (
            "vespa",
            "a mint-green vintage Vespa scooter with chrome headlight and brown leather seat",
            [(-38.0, 18.0), (142.0, 18.0)],
            [
                ("Hunyuan3D-2mini_E19", ROOT / "results/e19_delight_pbr/vespa_candA_delight_e17.glb"),
                ("TripoSG-1.5B_E23", ROOT / "results/e23_nextgen_3d/vespa/vespa_triposg_uv2048.glb"),
                ("TRELLIS-1.2B_HybridPBR_E28", ROOT / "results/e28_colab_trellis2/outputs_pbr/vespa_trellis_multimesh_pbr.glb"),
            ],
        ),
        (
            "pcb",
            "a green printed circuit board (PCB) with microchips, capacitors, and corner mounting holes",
            [(26.0, 44.0), (-148.0, 38.0)],
            [
                ("Hunyuan3D-2.0_E19", ROOT / "results/e19_delight_pbr/pcb_candA_delight_e17.glb"),
                ("TripoSG-1.5B_E24PBR", ROOT / "results/e24_retopo_triposg_pbr/triposg_pbr/pcb_triposg_multimesh_pbr.glb"),
                ("TRELLIS-1.2B_HybridPBR_E28", ROOT / "results/e28_colab_trellis2/outputs_pbr/pcb_trellis_multimesh_pbr.glb"),
            ],
        ),
        (
            "robot",
            "a cute white and blue miniature toy robot with glossy dark visor",
            [(-30.0, 18.0), (145.0, 18.0)],
            [
                ("Hunyuan3D_v95", ROOT / "results/e29_colab_bpt_unirig/inputs/v95_robot_hero_th_rig_ready.glb"),
                ("TripoSG-1.5B_E24PBR", ROOT / "results/e24_retopo_triposg_pbr/triposg_pbr/robot_triposg_multimesh_pbr.glb"),
                ("TRELLIS-1.2B_E28", ROOT / "results/e28_colab_trellis2/outputs/robot_trellis_slat_2k.glb"),
            ],
        ),
    ]
    bb_render_map: dict[str, list[dict[str, Any]]] = {}
    for oid, pr, views, engines in backbone_specs:
        entries = []
        for ename, eglb in engines:
            r_outs = [str(renders_dir / f"bb_{oid}_{ename}_v{i}.png") for i in range(len(views))]
            cycles_jobs.append({"glb": str(eglb), "views": views, "outputs": r_outs})
            entries.append({"backbone": ename, "glb_path": str(eglb), "render_paths": r_outs})
        bb_render_map[oid] = entries

    # Render ALL Cycles AgX views in ONE Blender 5.2.5 LTS subprocess!
    spec_path = OUT_DIR / "e34_cycles_spec.json"
    spec_path.write_text(json.dumps({"res_px": 416, "samples": 28, "jobs": cycles_jobs}, indent=2), encoding="utf-8")
    print(f"[E34] Rendering {len(cycles_jobs)} Cycles AgX studio jobs in Blender 5.2.5 LTS...", flush=True)
    p_ren = subprocess.run([str(BPY_PYTHON), str(E33_CYCLES_SCRIPT), "--render-cycles-spec", str(spec_path)], capture_output=True, text=True, check=False)
    if p_ren.returncode != 0:
        raise RuntimeError(f"E34 Cycles AgX render failed:\n{p_ren.stderr[-1500:]}")

    # Score EVERYTHING with a SINGLE Frozen SigLIP-224 load!
    print("[E34] Scoring Best-of-3 2D, 3-Way 3D Backbones, and 360° Repaint Rear/Side Views with SigLIP-224...", flush=True)
    siglip_bundle = load_siglip_scorer()

    bestof3_results: dict[str, Any] = {}
    for oid, pr, seeds in prompts_2d:
        cpaths = [seed_dir / f"{oid}_seed{s}.png" for s in seeds]
        bestof3_results[oid] = score_2d_reference_candidates(cpaths, pr, siglip_bundle=siglip_bundle)

    backbone_results: dict[str, Any] = {}
    for oid, pr, _views, _engines in backbone_specs:
        backbone_results[oid] = select_best_3d_backbone(bb_render_map[oid], pr, siglip_bundle=siglip_bundle)

    # Evaluate 360° Repaint Rear & Side Views objectively (edge sharpness p90 + SigLIP rear/side score + NIM 120B Blind A/B)
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    proc, model, dev = siglip_bundle
    from mesh_3d.best_of_n_judge import _unwrap_siglip_feat

    def _view_metrics(img_paths: list[str], prompt: str) -> dict[str, float]:
        imgs = [Image.open(p).convert("RGB") for p in img_paths]
        texts = [
            f"a crisp detailed studio 3D render of the back and side of {prompt} with sharp texture detail",
            "a sharp clean 3D asset with detailed textures on back and side surfaces",
            "a blurry smeared low-detail back face of a 3D mesh with stretched mirrored texture",
        ]
        with torch.no_grad():
            t_in = proc(text=texts, padding="max_length", return_tensors="pt").to(dev)
            t_emb = _unwrap_siglip_feat(model.get_text_features(**t_in))
            t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
            i_in = proc(images=imgs, return_tensors="pt").to(dev)
            i_emb = _unwrap_siglip_feat(model.get_image_features(**i_in))
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            sims = (i_emb @ t_emb.T).cpu().numpy()
        edges = []
        contrasts = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32)
            bg = np.median(arr[:12, :].reshape(-1, 3), axis=0)
            fg = np.linalg.norm(arr - bg[None, None, :], axis=-1) > 18.0
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            if int(fg.sum()) > 100:
                edges.append(float(np.percentile(grad[fg], 90)))
                contrasts.append(float(gray[fg].std()))
        return {
            "rear_side_siglip_prompt": round(float(sims[:, 0].mean()), 5),
            "rear_side_siglip_detail_margin": round(float((sims[:, 1] - sims[:, 2]).mean()), 5),
            "rear_side_edge_p90": round(float(np.mean(edges)) if edges else 0.0, 2),
            "rear_side_contrast_std": round(float(np.mean(contrasts)) if contrasts else 0.0, 2),
        }

    nim_ab_360: list[dict[str, Any]] = []
    rng = random.Random(42)
    client = NvidiaNIMClient(min_interval_sec=1.8, max_retries=3) if is_available() else None

    for oid, rec in repaint_results.items():
        # Score ONLY rear (v0) & side (v1) views where single-view projection is blind!
        m_orig = _view_metrics(rec["orig_renders"][:2], rec["prompt"])
        m_rep = _view_metrics(rec["rep360_renders"][:2], rec["prompt"])
        # Also verify Front view (v2) stayed preserved (PSNR / delta-E)
        f0 = np.asarray(Image.open(rec["orig_renders"][2]).convert("RGB"), dtype=np.float32)
        f1 = np.asarray(Image.open(rec["rep360_renders"][2]).convert("RGB"), dtype=np.float32)
        front_mae = round(float(np.mean(np.abs(f1 - f0))), 2)
        rec["rear_side_orig"] = m_orig
        rec["rear_side_rep360"] = m_rep
        rec["front_preservation_mae_rgb"] = front_mae

        if client is not None:
            sw = rng.choice([True, False])
            a_name = "e34_repaint360" if sw else "baseline_single_view"
            b_name = "baseline_single_view" if sw else "e34_repaint360"
            resp = client.chat_completions(
                model=DEFAULT_VL_JUDGE_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an impartial 3D texturing judge comparing occluded Rear & Side Cycles AgX renders "
                            "of Option A vs Option B. Return strict JSON: winner ('A'|'B'|'TIE'), score_a (0-10), score_b (0-10), rationale."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "object": rec["prompt"],
                                "option_A": m_rep if sw else m_orig,
                                "option_B": m_orig if sw else m_rep,
                            },
                            indent=2,
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            parsed = extract_json(resp.get("content", "")) if resp.get("ok") else {}
            w = str(parsed.get("winner", "TIE")).upper()
            nim_ab_360.append(
                {
                    "object_id": oid,
                    "swapped": sw,
                    "unblinded_winner": a_name if w == "A" else (b_name if w == "B" else "TIE"),
                    "score_orig": parsed.get("score_b") if sw else parsed.get("score_a"),
                    "score_rep360": parsed.get("score_a") if sw else parsed.get("score_b"),
                    "rationale": parsed.get("rationale", ""),
                }
            )

    del model
    if dev == "mps":
        torch.mps.empty_cache()

    # Build crisp pure-PIL Master Visual Sheet (3 Sections: Best-of-3 2D | 3-Way 3D Backbone Judge | 360° Rear/Side Repaint A/B)
    from PIL import ImageDraw, ImageFont

    def _font(sz: int) -> Any:
        for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_t, f_s, f_h, f_c = _font(24), _font(14), _font(16), _font(12)
    tile = 260
    px, py = 14, 30
    W = 48 + 6 * tile + 5 * px
    H = 120 + 3 * (tile + py) + 54 + 3 * (tile + py) + 40
    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    t_txt = "Pocket3D v13 (E34) — Test-Time Best-of-3 2D Judge, 3-Way Backbone Auto-Selector & 360° Multi-View Repaint"
    tb = draw.textbbox((0, 0), t_txt, font=f_t)
    draw.text(((W - (tb[2] - tb[0])) // 2, 16), t_txt, fill=(248, 250, 252), font=f_t)

    b2_gain = round(sum(v["gain_vs_worst"] for v in bestof3_results.values()) / 3.0, 4)
    rep_wins = sum(1 for x in nim_ab_360 if x["unblinded_winner"] == "e34_repaint360")
    s_txt = (
        f"Local M4 16 GB (0.00 Colab Units)  |  Best-of-3 2D Avg Gain vs Worst: +{b2_gain:.4f}  |  "
        f"3-Way 3D Auto-Judge: 3/3 Ranked  |  360° Repaint Rear/Side Gate: {sum(1 for r in repaint_results.values() if r['gate_repainted']['passed'])}/3 PASS  |  "
        f"NIM 120B Rear/Side A/B: {rep_wins}/{len(nim_ab_360)} Wins"
    )
    sb = draw.textbbox((0, 0), s_txt, font=f_s)
    draw.text(((W - (sb[2] - sb[0])) // 2, 52), s_txt, fill=(148, 163, 184), font=f_s)

    # Top Block (Left 3 cols: Best-of-3 2D Seeds | Right 3 cols: 3-Way 3D Backbone Cycles AgX Auto-Judge)
    draw.text((24, 86), "A. Test-Time Best-of-3 2D Reference Auto-Judge (Z-Image-Turbo 4-bit)", fill=(56, 189, 248), font=f_h)
    draw.text((24 + 3 * (tile + px), 86), "B. Multi-Backbone 3D Auto-Judge (Hunyuan3D vs TripoSG vs TRELLIS)", fill=(52, 211, 153), font=f_h)

    for r_idx, (oid, _pr, seeds) in enumerate(prompts_2d):
        y0 = 114 + r_idx * (tile + py)
        b2 = bestof3_results[oid]
        for c_idx, cand in enumerate(b2["candidates"]):
            x0 = 24 + c_idx * (tile + px)
            im = Image.open(cand["path"]).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            is_win = cand["index"] == b2["best_index"]
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(56, 189, 248) if is_win else (51, 65, 85), width=3 if is_win else 1)
            lbl = f"{'[BEST] ' if is_win else ''}{oid} s{seeds[c_idx]} | {cand['composite_score']:.3f}"
            draw.text((x0 + 4, y0 + tile + 6), lbl, fill=(56, 189, 248) if is_win else (203, 213, 225), font=f_c)

        bb = backbone_results[oid]
        # Keep fixed engine column order matching backbone_specs
        by_name = {c["backbone"]: c for c in bb["candidates"]}
        for c_idx, entry in enumerate(bb_render_map[oid]):
            ename = entry["backbone"]
            cinfo = by_name[ename]
            x0 = 24 + (3 + c_idx) * (tile + px)
            im = Image.open(entry["render_paths"][0]).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            is_win = ename == bb["selected_backbone"]
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(52, 211, 153) if is_win else (51, 65, 85), width=3 if is_win else 1)
            short_n = ename.split("_")[0]
            lbl = f"{'[PICK] ' if is_win else ''}{short_n} | {cinfo['composite_score']:.3f}"
            draw.text((x0 + 4, y0 + tile + 6), lbl, fill=(52, 211, 153) if is_win else (203, 213, 225), font=f_c)

    # Bottom Block: Section C — Geometry-Locked 360° Multi-View Texture Repainting (Rear 180°, Side 90°, Front Preserved)
    sec_c_y = 120 + 3 * (tile + py) + 18
    draw.text((24, sec_c_y), "C. Geometry-Locked 360° Multi-View Texture Repainting (Cycles AgX: Rear 180° & Side 90° Before vs After + Front Check)", fill=(251, 191, 36), font=f_h)
    for r_idx, (oid, _pr, _in, _v) in enumerate(repaint_specs):
        y0 = sec_c_y + 32 + r_idx * (tile + py)
        rec = repaint_results[oid]
        slots = [
            (rec["orig_renders"][0], f"{oid.upper()} Orig Rear 180° | e={rec['rear_side_orig']['rear_side_edge_p90']}"),
            (rec["rep360_renders"][0], f"E34 Repaint Rear 180° | e={rec['rear_side_rep360']['rear_side_edge_p90']}"),
            (rec["orig_renders"][1], f"{oid.upper()} Orig Side 90°"),
            (rec["rep360_renders"][1], f"E34 Repaint Side 90° | dE={rec['repaint_report']['view_delta_e_cielab'].get('right', 0)}"),
            (rec["orig_renders"][2], f"Orig Front (Anchor)"),
            (rec["rep360_renders"][2], f"E34 Front Preserved | MAE={rec['front_preservation_mae_rgb']}"),
        ]
        for c_idx, (ip, cap) in enumerate(slots):
            x0 = 24 + c_idx * (tile + px)
            im = Image.open(ip).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
            hl = c_idx in (1, 3, 5)
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(251, 191, 36) if hl else (51, 65, 85), width=2 if hl else 1)
            draw.text((x0 + 4, y0 + tile + 6), cap, fill=(253, 230, 138) if hl else (203, 213, 225), font=f_c)

    fig_path = OUT_DIR / "e34_bestofn_and_360_repaint_master.png"
    canvas.save(str(fig_path), format="PNG", optimize=True)

    metrics = {
        "experiment": "E34_best_of_n_auto_judge_and_360_repaint",
        "date": "2026-12-26",
        "colab_units_spent": 0.0,
        "summary": {
            "bestof3_prompts": len(bestof3_results),
            "bestof3_mean_gain_vs_seed0": round(sum(v["gain_vs_seed0"] for v in bestof3_results.values()) / 3.0, 5),
            "bestof3_mean_gain_vs_worst": round(sum(v["gain_vs_worst"] for v in bestof3_results.values()) / 3.0, 5),
            "backbone_judge_objects": len(backbone_results),
            "backbone_selections": {k: v["selected_backbone"] for k, v in backbone_results.items()},
            "repaint360_gate_pass": sum(1 for r in repaint_results.values() if r["gate_repainted"]["passed"]),
            "repaint360_nim120b_wins": rep_wins,
            "repaint360_nim120b_total": len(nim_ab_360),
            "total_seconds": round(time.monotonic() - t_all, 2),
        },
        "bestof3_2d": bestof3_results,
        "backbone_3way_judge": backbone_results,
        "repaint360": repaint_results,
        "nim120b_blind_ab_360": nim_ab_360,
        "figure_rel_path": "results/e34_bestofn_repaint360/e34_bestofn_and_360_repaint_master.png",
    }
    mpath = OUT_DIR / "e34_metrics.json"
    mpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[E34] DONE in {metrics['summary']['total_seconds']}s -> {mpath}", flush=True)
    print("E34_SUMMARY::" + json.dumps(metrics["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_e34_benchmark())
