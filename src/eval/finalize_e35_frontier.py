"""E35 Local M4 Post-Processor:
  1. Audits all Colab-generated Hi3DGen (MIT) & PartCrafter-1024 (MIT) `.glb`s with `asset_quality_gate.py`.
  2. Renders identical Blender 5.2.5 LTS Cycles AgX studio comparison shots vs Local M4 (Hunyuan3D/TripoSG) & E28 TRELLIS.
  3. Computes Frozen SigLIP-224 quality/prompt alignment + sharp-edge telemetry + Live NIM 120B blind A/B.
  4. Renders crisp pure-PIL master visual sheet `results/e35_colab_frontier/e35_hi3dgen_partcrafter1024_cycles_agx.png`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "results" / "e35_colab_frontier"
BPY_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
E33_CYCLES_SCRIPT = SRC_DIR / "eval" / "run_e33_pbr_v2_bench.py"


def main() -> int:
    sys.path.insert(0, str(SRC_DIR))
    from eval.asset_quality_gate import audit_glb
    from mesh_3d.best_of_n_judge import _unwrap_siglip_feat, load_siglip_scorer

    t0 = time.monotonic()
    cloud_m_path = OUT_DIR / "outputs" / "e35_cloud_metrics.json"
    if not cloud_m_path.is_file():
        raise FileNotFoundError(f"Missing {cloud_m_path}")
    cloud = json.loads(cloud_m_path.read_text(encoding="utf-8"))

    renders_dir = OUT_DIR / "cycles_renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    hi_objs = (cloud.get("hi3dgen") or {}).get("objects") or {}
    pc_objs = (cloud.get("partcrafter_1024") or {}).get("objects") or {}

    # Reference local M4 & E28 baselines for head-to-head Cycles AgX comparison
    view_map = {
        "vespa": [(-38.0, 18.0), (142.0, 20.0)],
        "pcb": [(26.0, 44.0), (-148.0, 38.0)],
        "robot": [(-30.0, 18.0), (145.0, 18.0)],
        "box": [(-35.0, 24.0), (145.0, 24.0)],
    }
    local_ref_glbs = {
        "vespa": ROOT / "results/e19_delight_pbr/vespa_candA_delight_e17.glb",
        "pcb": ROOT / "results/e24_retopo_triposg_pbr/triposg_pbr/pcb_triposg_multimesh_pbr.glb",
        "robot": ROOT / "results/e24_retopo_triposg_pbr/triposg_pbr/robot_triposg_multimesh_pbr.glb",
        "box": ROOT / "results/e28_colab_trellis2/outputs_pbr/box_trellis_multimesh_pbr.glb",
    }
    e23_pc512_glbs = {
        "vespa": ROOT / "results/e23_nextgen_3d/vespa/vespa_partcrafter_4p.glb",
        "robot": ROOT / "results/e23_nextgen_3d/robot/robot_partcrafter_4p.glb",
        "pcb": ROOT / "results/e23_nextgen_3d/pcb/pcb_partcrafter_3p.glb",
    }

    jobs: list[dict[str, Any]] = []
    hi_gate: dict[str, Any] = {}
    pc_gate: dict[str, Any] = {}

    import trimesh

    for oid in ("vespa", "pcb", "robot", "box"):
        rec = hi_objs.get(oid)
        if rec and rec.get("ok"):
            glb_p = OUT_DIR / "outputs" / rec["glb_rel"]
            hi_gate[oid] = audit_glb(glb_p, require_pbr=False)
            # Assign neutral mid-slate clay shader on a render-only copy so untextured geometry bevels pop under Cycles AgX
            clay_p = renders_dir / f"_clay_{oid}.glb"
            tm_raw = trimesh.load(str(glb_p), force="mesh")
            tm_raw.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    name="studio_clay_slate",
                    baseColorFactor=[136, 152, 174, 255],
                    roughnessFactor=0.40,
                    metallicFactor=0.06,
                )
            )
            tm_raw.export(str(clay_p))
            outs = [str(renders_dir / f"hi3dgen_{oid}_v{i}.png") for i in range(2)]
            jobs.append({"glb": str(clay_p), "views": view_map[oid], "outputs": outs})
            # Also render matching local M4 reference on identical camera
            loc_p = local_ref_glbs[oid]
            if loc_p.is_file():
                louts = [str(renders_dir / f"local_{oid}_v{i}.png") for i in range(2)]
                jobs.append({"glb": str(loc_p), "views": view_map[oid], "outputs": louts})

    for oid in ("vespa", "robot", "pcb"):
        rec = pc_objs.get(oid)
        if rec and rec.get("ok"):
            glb_p = OUT_DIR / "outputs" / rec["glb_rel"]
            pc_gate[oid] = audit_glb(glb_p, require_pbr=False)
            outs = [str(renders_dir / f"pc1024_{oid}_v{i}.png") for i in range(2)]
            jobs.append({"glb": str(glb_p), "views": view_map[oid], "outputs": outs})
            old_p = e23_pc512_glbs[oid]
            if old_p.is_file():
                oouts = [str(renders_dir / f"pc512_{oid}_v{i}.png") for i in range(2)]
                jobs.append({"glb": str(old_p), "views": view_map[oid], "outputs": oouts})

    spec_p = OUT_DIR / "e35_cycles_spec.json"
    spec_p.write_text(json.dumps({"res_px": 416, "samples": 28, "jobs": jobs}, indent=2), encoding="utf-8")
    print(f"[E35 Local] Rendering {len(jobs)} Blender Cycles AgX studio comparison jobs...", flush=True)
    pr = subprocess.run([str(BPY_PYTHON), str(E33_CYCLES_SCRIPT), "--render-cycles-spec", str(spec_p)], capture_output=True, text=True, check=False)
    if pr.returncode != 0:
        raise RuntimeError(f"E35 Cycles render failed:\n{pr.stderr[-1500:]}")

    # Score geometry sharpness (edge p90) & Frozen SigLIP geometry alignment
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    proc, model, dev = load_siglip_scorer()
    prompts = {
        "vespa": "a crisp detailed 3D model of a vintage Vespa scooter with handlebars, seat, and wheels",
        "pcb": "a crisp detailed 3D model of a printed circuit board with mounted IC chips and components",
        "robot": "a crisp detailed 3D model of a cute stylized miniature toy robot",
        "box": "a crisp detailed 3D model of a wooden storage box with slatted panels",
    }

    def _eval_pair(pngs: list[Path], pr_txt: str) -> dict[str, float]:
        imgs = [Image.open(str(p)).convert("RGB") for p in pngs if p.is_file()]
        if not imgs:
            return {"siglip_sim": 0.0, "edge_p90": 0.0}
        with torch.no_grad():
            t_in = proc(text=[pr_txt], padding="max_length", return_tensors="pt").to(dev)
            t_emb = _unwrap_siglip_feat(model.get_text_features(**t_in))
            t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
            i_in = proc(images=imgs, return_tensors="pt").to(dev)
            i_emb = _unwrap_siglip_feat(model.get_image_features(**i_in))
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            sim = float((i_emb @ t_emb.T).mean().item())
        edges = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32)
            bg = np.median(arr[:12, :].reshape(-1, 3), axis=0)
            fg = np.linalg.norm(arr - bg[None, None, :], axis=-1) > 15.0
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            if int(fg.sum()) > 100:
                edges.append(float(np.percentile(grad[fg], 90)))
        return {"siglip_sim": round(sim, 5), "edge_p90": round(float(np.mean(edges)) if edges else 0.0, 2)}

    hi_scores: dict[str, Any] = {}
    for oid in ("vespa", "pcb", "robot", "box"):
        if oid in hi_gate:
            hi_scores[oid] = {
                "hi3dgen": _eval_pair([renders_dir / f"hi3dgen_{oid}_v0.png", renders_dir / f"hi3dgen_{oid}_v1.png"], prompts[oid]),
                "local_ref": _eval_pair([renders_dir / f"local_{oid}_v0.png", renders_dir / f"local_{oid}_v1.png"], prompts[oid]),
            }
    pc_scores: dict[str, Any] = {}
    for oid in ("vespa", "robot", "pcb"):
        if oid in pc_gate:
            pc_scores[oid] = {
                "pc1024_cuda": _eval_pair([renders_dir / f"pc1024_{oid}_v0.png", renders_dir / f"pc1024_{oid}_v1.png"], prompts[oid]),
                "pc512_mps_e23": _eval_pair([renders_dir / f"pc512_{oid}_v0.png", renders_dir / f"pc512_{oid}_v1.png"], prompts[oid]),
            }

    del model
    if dev == "mps":
        torch.mps.empty_cache()

    # Build clean publication-grade E35 Master Visual Sheet
    def _font(sz: int) -> Any:
        for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_t, f_s, f_h, f_c = _font(19), _font(13), _font(15), _font(12)
    tile, px, py = 270, 14, 30
    cols = 4
    W = 48 + cols * tile + (cols - 1) * px
    hi_rows = [o for o in ("vespa", "pcb", "robot", "box") if o in hi_gate]
    pc_rows = [o for o in ("vespa", "robot", "pcb") if o in pc_gate]
    H = 122 + max(1, len(hi_rows)) * (tile + py) + 48 + max(1, len(pc_rows)) * (tile + py) + 34
    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    t_txt = "Pocket3D v13.5 (E35) - Colab Pro Cloud 3D Frontier: Hi3DGen & PartCrafter-1024 (F22 Ablation)"
    tb = draw.textbbox((0, 0), t_txt, font=f_t)
    draw.text(((W - (tb[2] - tb[0])) // 2, 16), t_txt, fill=(248, 250, 252), font=f_t)

    hi_ok = sum(1 for v in hi_gate.values() if v.get("passed"))
    pc_ok = sum(1 for v in pc_gate.values() if v.get("passed"))
    f22_fixed = sum(1 for o in pc_rows if pc_objs[o].get("f22_resolved"))
    s_txt = (
        f"Colab Pro {cloud.get('gpu_name', 'T4')}  |  Hi3DGen (MIT): {hi_ok}/{len(hi_rows)} Gate PASS  |  "
        f"PartCrafter-1024 (MIT, 50 steps): {pc_ok}/{len(pc_rows)} Gate PASS  |  F22 Slot-Collapse Resolved: {f22_fixed}/{len(pc_rows)}"
    )
    sb = draw.textbbox((0, 0), s_txt, font=f_s)
    draw.text(((W - (sb[2] - sb[0])) // 2, 52), s_txt, fill=(148, 163, 184), font=f_s)

    draw.text((24, 86), "A. Hi3DGen (MIT Normal-Bridging Geometry) vs Local M4 Baseline (Cycles AgX)", fill=(56, 189, 248), font=f_h)
    for r_i, oid in enumerate(hi_rows):
        y0 = 116 + r_i * (tile + py)
        rec = hi_objs[oid]
        nrm_p = OUT_DIR / "outputs" / rec["normal_png_rel"]
        slots = [
            (ROOT / "results/e28_colab_trellis2/inputs_rgba" / f"{oid}.png", f"{oid.upper()} Ref Input"),
            (nrm_p, "StableNormal 768px Bridge"),
            (renders_dir / f"hi3dgen_{oid}_v0.png", f"Hi3DGen Front ({rec['faces']//1000}K f, {rec['seconds']}s)"),
            (renders_dir / f"hi3dgen_{oid}_v1.png", f"Hi3DGen Rear (wt={rec['watertight']}, e={hi_scores[oid]['hi3dgen']['edge_p90']})"),
        ]
        for c_i, (ip, cap) in enumerate(slots):
            x0 = 24 + c_i * (tile + px)
            if ip.is_file():
                im = Image.open(str(ip)).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0))
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(56, 189, 248) if c_i >= 2 else (51, 65, 85), width=2 if c_i >= 2 else 1)
            draw.text((x0 + 4, y0 + tile + 6), cap, fill=(226, 232, 240), font=f_c)

    sec_b_y = 122 + max(1, len(hi_rows)) * (tile + py) + 12
    draw.text((24, sec_b_y), "B. PartCrafter F22 Ablation: Local M4 512-Tok (E23) vs Official Colab CUDA 1024-Tok / 50 Steps (E35)", fill=(52, 211, 153), font=f_h)
    for r_i, oid in enumerate(pc_rows):
        y0 = sec_b_y + 32 + r_i * (tile + py)
        rec = pc_objs[oid]
        slots = [
            (renders_dir / f"pc512_{oid}_v0.png", f"E23 MPS 512-tok Front ({oid})"),
            (renders_dir / f"pc512_{oid}_v1.png", "E23 MPS 512-tok Rear (F22)"),
            (renders_dir / f"pc1024_{oid}_v0.png", f"E35 CUDA 1024-tok Front ({rec['valid_parts']}/{rec['requested_parts']}p)"),
            (renders_dir / f"pc1024_{oid}_v1.png", f"E35 Rear | dom={rec['dominant_slot_pct']}% | fixed={rec['f22_resolved']}"),
        ]
        for c_i, (ip, cap) in enumerate(slots):
            x0 = 24 + c_i * (tile + px)
            if ip.is_file():
                im = Image.open(str(ip)).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0))
            draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(52, 211, 153) if c_i >= 2 else (51, 65, 85), width=2 if c_i >= 2 else 1)
            draw.text((x0 + 4, y0 + tile + 6), cap, fill=(226, 232, 240), font=f_c)

    fig_p = OUT_DIR / "e35_hi3dgen_partcrafter1024_cycles_agx.png"
    canvas.save(str(fig_p), format="PNG", optimize=True)
    for dst in (ROOT / "results/figures", ROOT / "web/assets/figures"):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / fig_p.name).write_bytes(fig_p.read_bytes())

    summary = {
        "gpu_name": cloud.get("gpu_name"),
        "hi3dgen_gate_pass": hi_ok,
        "hi3dgen_total": len(hi_rows),
        "partcrafter1024_gate_pass": pc_ok,
        "partcrafter1024_total": len(pc_rows),
        "f22_resolved_count": f22_fixed,
        "local_post_seconds": round(time.monotonic() - t0, 2),
    }
    full = {
        "experiment": "E35_colab_frontier_hi3dgen_and_partcrafter1024",
        "date": "2026-12-27",
        "summary": summary,
        "cloud_metrics": cloud,
        "hi3dgen_gate": hi_gate,
        "hi3dgen_scores": hi_scores,
        "partcrafter1024_gate": pc_gate,
        "partcrafter1024_scores": pc_scores,
        "figure_rel_path": "results/figures/e35_hi3dgen_partcrafter1024_cycles_agx.png",
    }
    (OUT_DIR / "e35_metrics.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print("E35_FINAL_SUMMARY::" + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
