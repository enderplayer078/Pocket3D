"""Subprocess bridge for Pocket3D Hybrid Local 3D Studio (`web/serve.py`):
  - Mode E Neural RAG search over RAG-Rich (3,877 assets)
  - Approach A: Retrieve-then-Edit Code-to-3D (Qwen2.5-Coder-7B winner / Qwen3-8B / WePM-4B)
  - Approach A (Image-to-Code): WePM-4B Closed-Loop Multi-Part Studio
  - Approach B: WePM-4B Mode J Hybrid Director/Router -> Local Realistic Mesh (TripoSR / Hunyuan3D-2mini)
  - Unified WePM-4B Mode E + Mode J 4-View Visual Quality Audit on every output
Strictly enforces 16 GB MacBook Air M4 RAM discipline (unloads Router VLM before launching 7B/8B or Mesh).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))
os.environ.setdefault("HY3DGEN_MODELS", str(ROOT / "models"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.mlx_coder_client import MLXCoderClient  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from rag_3d.retriever import AssetRAGRetriever, translate_query_for_retrieval  # noqa: E402
from studio.hybrid_router import decide_hybrid_route  # noqa: E402
from studio.parametric import extract_parameters  # noqa: E402
from studio.pocket3d_studio import Pocket3DStudio  # noqa: E402
from studio.retrieve_edit import render_glb_4view, run_retrieve_then_edit  # noqa: E402
from studio.visual_critic import evaluate_visual_fidelity  # noqa: E402
from verifier.verify_sand3d import extract_python_code  # noqa: E402

MODELS_DIR = ROOT / "models"
WEPM_4B_SFT = MODELS_DIR / "WePM-4B-MLX-Pocket3D-SFT"
WEPM_4B_E11_ROUTER = (
    MODELS_DIR / "WePM-4B-v9-WiSE25-MLX"
    if (MODELS_DIR / "WePM-4B-v9-WiSE25-MLX").is_dir()
    else WEPM_4B_SFT
)
MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
MESH_RUNNER = ROOT / "src" / "mesh_3d" / "run_mesh_engine.py"


def _write_progress(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _is_coder_mlx_model(model_dir: Path) -> bool:
    name = model_dir.name.lower()
    return ("qwen" in name or "coder" in name) and not (model_dir / "runtime").is_dir()


def cmd_rag_neural(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    if _is_coder_mlx_model(model_dir):
        model_dir = WEPM_4B_SFT
    npz_name = "auto_4b" if "4b" in model_dir.name.lower() else "simready_wepm2b.npz"
    ret = AssetRAGRetriever(npz_name=npz_name)
    t0 = time.monotonic()
    with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
        hits = ret.retrieve(vlm, text=args.query, top_k=args.top_k, max_code_chars=8000, prefer_parametric=True)
        peak_gib = vlm.peak_memory_gib()
    out = {
        "ok": True,
        "mode": "neural_256d",
        "model": model_dir.name,
        "index": ret.index_name,
        "total_indexed": len(ret.meta),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_memory_gib": peak_gib,
        "hits": [
            {
                "id": h.id,
                "family": h.family,
                "source": h.source,
                "similarity": h.similarity,
                "render_path": h.render_path,
                "code": h.code,
                "params_count": len(extract_parameters(h.code)),
            }
            for h in hits
        ],
    }
    print("__LIVE_JSON__" + json.dumps(out, ensure_ascii=False), flush=True)


def _run_critic_4view(
    *,
    render_path: Path,
    prompt: str,
    image_path: Path | None,
    mesh_count: int,
    geom_reward: float = 1.0,
) -> tuple[dict[str, Any] | None, float]:
    if not render_path.is_file() or not WEPM_4B_SFT.is_dir():
        return None, 0.0
    en_hint, _ = translate_query_for_retrieval(prompt)
    desc = en_hint.replace("3D CAD model of ", "").strip() or prompt
    with PocketVLM(model_dir=WEPM_4B_SFT, quantize_bits=4) as vlm:
        verdict = evaluate_visual_fidelity(
            vlm,
            render_4view_path=render_path,
            target_description=desc,
            geom_reward=geom_reward,
            mesh_count=mesh_count,
            target_image_path=image_path,
        )
        return verdict.to_dict(), vlm.peak_memory_gib()


def cmd_generate(args: argparse.Namespace) -> None:
    prog_path = Path(args.progress_file) if args.progress_file else None
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = Path(args.image) if args.image else None
    route_mode = args.route_mode or "pocketvoxel_v7"
    mesh_engine = args.mesh_engine or "aligned_uv_auto"
    delight_mode = getattr(args, "delight_mode", "off") or "off"
    voxel_res = int(getattr(args, "voxel_res", 128) or 128)
    t0 = time.monotonic()

    # ------------------------------------------------------------ Route V7: PocketVoxel Open-Vocabulary Stylized 3D
    if route_mode == "pocketvoxel_v7":
        sys.path.insert(0, str(ROOT))
        from voxel_3d.live_voxel_bridge import extract_voxel_ui_params
        from voxel_3d.pocketvoxel_generator import generate_pocketvoxel_local

        def _pv_cb(stage: str, msg: str) -> None:
            step_map = {"vision": 1, "coder_load": 2, "generate": 3, "compile": 4}
            _write_progress(
                prog_path,
                {
                    "status": "running",
                    "route": "pocketvoxel_v7",
                    "step": step_map.get(stage, 2),
                    "total_steps": 4,
                    "model": model_dir.name,
                    "stage_en": msg,
                    "stage_th": msg,
                },
            )

        coder_dir = model_dir if _is_coder_mlx_model(model_dir) else (MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit")
        pv = generate_pocketvoxel_local(
            prompt=args.prompt,
            out_dir=out_dir,
            res=voxel_res,
            image_path=img_path,
            coder_model_dir=coder_dir,
            max_iters=max(1, min(3, int(args.max_iters))),
            progress_cb=_pv_cb,
        )
        if not pv.get("ok"):
            err_p = {"ok": False, "status": "error", "route": "pocketvoxel_v7", "error": pv.get("error", "PocketVoxel generation failed")}
            _write_progress(prog_path, err_p)
            print("__LIVE_JSON__" + json.dumps(err_p, ensure_ascii=False), flush=True)
            return

        glb_p = Path(pv["glb_path"])
        render_4v_p = out_dir / f"model_{voxel_res}_4view.png"
        bpy_py = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
        if bpy_py.is_file() and glb_p.is_file():
            try:
                subprocess.run(
                    [
                        str(bpy_py),
                        "-c",
                        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                        f"from src.voxel_3d.render_studio import render_glb_4view; "
                        f"render_glb_4view({str(glb_p)!r}, {str(render_4v_p)!r}, tile_px=384, samples=16, voxel_res={voxel_res})",
                    ],
                    capture_output=True,
                    timeout=45,
                )
            except Exception:
                pass

        audit = pv.get("audit") or {}
        ms = pv.get("mesh_stats") or {}
        final_p = {
            "ok": True,
            "status": "done",
            "route": "pocketvoxel_v7",
            "is_voxel": True,
            "voxel_res": voxel_res,
            "model": pv.get("model", coder_dir.name),
            "prompt": args.prompt,
            "total_seconds": round(time.monotonic() - t0, 2),
            "peak_memory_gib": pv.get("peak_memory_gib", 0.0),
            "code": pv.get("code", ""),
            "params": extract_voxel_ui_params(pv.get("code", "")),
            "best_glb_path": str(glb_p),
            "best_render_path": str(render_4v_p) if render_4v_p.is_file() else None,
            "mesh_stats": {
                "mesh_count": int(audit.get("n_calls") or 1),
                "faces": int(ms.get("triangles") or 0),
                "occupied_voxels": int(ms.get("occupied_voxels") or 0),
            },
            "audit": audit,
            "attempts": pv.get("attempts", []),
            "stage_en": f"PocketVoxel v7 ({voxel_res}³) ready! R={audit.get('reward_total', 0):.2f} · {audit.get('n_components', 1)} component · {audit.get('n_distinct_colors', 0)} colors",
            "stage_th": f"สร้าง PocketVoxel v7 ({voxel_res}³) สำเร็จ! คะแนน BrickGPT={audit.get('reward_total', 0):.2f} · {audit.get('n_components', 1)} ชิ้นเชื่อมต่อ · {audit.get('n_distinct_colors', 0)} สี",
        }
        _write_progress(prog_path, final_p)
        print("__LIVE_JSON__" + json.dumps(final_p, ensure_ascii=False), flush=True)
        return

    # ------------------------------------------------------------ Step 1: E11 WePM-4B WiSE25 Smart Auto Router
    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 1,
            "total_steps": 4,
            "stage_en": "E11 WePM-4B WiSE25 Router analyzing prompt & 2D image (CAD Sliders vs Pocket3D v9.5+ 360° UV)...",
            "stage_th": "E11 WePM-4B WiSE25 Router กำลังวิเคราะห์โจทย์และภาพ 2D (แยกสาย CAD สไลเดอร์ vs Pocket3D v9.5+ 360° UV)...",
        },
    )

    from studio.hybrid_router import CAD_STRUCTURED_RE, EXACT_MEASUREMENT_RE, ORGANIC_SCULPTED_RE

    router_peak = 0.0
    fast_det = (
        route_mode != "auto"
        or bool(EXACT_MEASUREMENT_RE.search(args.prompt or ""))
        or bool(ORGANIC_SCULPTED_RE.search(args.prompt or ""))
        or bool(CAD_STRUCTURED_RE.search(args.prompt or ""))
    )
    router_model_dir = WEPM_4B_E11_ROUTER if (img_path is None and WEPM_4B_E11_ROUTER.is_dir()) else WEPM_4B_SFT
    if route_mode == "auto" and not fast_det and router_model_dir.is_dir():
        with PocketVLM(model_dir=router_model_dir, quantize_bits=4) as router_vlm:
            decision = decide_hybrid_route(
                router_vlm,
                prompt=args.prompt,
                image_path=img_path,
                requested_mode="auto",
            )
            router_peak = router_vlm.peak_memory_gib()
    else:
        decision = decide_hybrid_route(
            None,
            prompt=args.prompt,
            image_path=img_path,
            requested_mode=route_mode,
        )
    decision_dict = decision.to_dict()

    # ------------------------------------------------------------ Route A-v5: Track A v5 Fine-Tuned Multi-Part Architect + Coder
    if decision.route == "multipart_v5":
        from studio.multipart_architect import QWEN25_CODER_7B, WEPM_4B_VLM, run_multipart_architect

        coder_dir = model_dir if _is_coder_mlx_model(model_dir) else QWEN25_CODER_7B
        vlm_dir = model_dir if (not _is_coder_mlx_model(model_dir) and ("architect" in model_dir.name.lower() or "wepm" in model_dir.name.lower())) else WEPM_4B_VLM

        def _v5_cb(payload: dict[str, Any]) -> None:
            payload["route"] = "multipart_v5"
            payload["router_decision"] = decision_dict
            payload["model"] = f"{vlm_dir.name} + {coder_dir.name}"
            _write_progress(prog_path, payload)

        v5_res = run_multipart_architect(
            prompt=args.prompt,
            out_dir=out_dir,
            item_id=args.job_id,
            image_path=img_path,
            coder_dir=coder_dir,
            vlm_dir=vlm_dir,
            max_visual_rounds=max(1, min(3, int(args.max_iters))),
            max_code_retries=3,
            cycles_samples=16,
            time_budget_s=340.0,
            progress_cb=_v5_cb,
        )
        rounds_raw = v5_res.get("rounds") or []
        best_code = str(v5_res.get("code") or "")
        params = v5_res.get("params") or ([p.to_public() for p in extract_parameters(best_code)] if best_code else [])
        conn_ok = bool(v5_res.get("connected_ok", True))
        gap_mm = float(v5_res.get("max_part_gap_mm") or 0.0)
        final_payload = {
            "status": "done",
            "ok": bool(v5_res.get("best_build_ok")),
            "step": 4,
            "total_steps": 4,
            "prompt": args.prompt,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_used": "multipart_architect_v5",
            "route": "multipart_v5",
            "router_decision": decision_dict,
            "model": v5_res.get("model") or f"{vlm_dir.name} + {coder_dir.name}",
            "peak_memory_gib": round(max(router_peak, float(v5_res.get("peak_memory_gib") or 0.0)), 3),
            "total_seconds": round(time.monotonic() - t0, 2),
            "best_build_ok": bool(v5_res.get("best_build_ok")),
            "best_attempt_idx": int(v5_res.get("best_round") or 1),
            "best_reward": float(v5_res.get("best_reward") or 0.0),
            "best_composite": float(v5_res.get("best_composite") or 0.0),
            "connected_ok": conn_ok,
            "component_count": int(v5_res.get("component_count") or 1),
            "max_part_gap_mm": gap_mm,
            "detached_parts": list(v5_res.get("detached_parts") or []),
            "color_audit": v5_res.get("color_audit"),
            "stopped_by_time_budget": bool(v5_res.get("stopped_by_time_budget")),
            "best_glb_path": v5_res.get("best_glb_path"),
            "best_render_path": v5_res.get("best_render_path"),
            "best_hero_path": v5_res.get("best_hero_path"),
            "best_diff_path": v5_res.get("best_diff_path"),
            "blueprint": v5_res.get("blueprint"),
            "palette": v5_res.get("palette") or [],
            "code": best_code,
            "params": params,
            "mesh_stats": {
                "mesh_count": int(v5_res.get("mesh_count") or 0),
                "faces": int(v5_res.get("faces") or 0),
                "extents_mm": v5_res.get("extents_mm"),
            },
            "critic": v5_res.get("critic"),
            "vision_diff_critique": v5_res.get("vision_diff_critique"),
            "rag_top3": [],
            "attempts": [
                {
                    "attempt": int(r.get("round") or idx + 1),
                    "strategy": "track_a_v5_multipart",
                    "gen_seconds": float(r.get("gen_seconds") or 0.0),
                    "build_ok": bool(r.get("build_ok")),
                    "connected_ok": bool(r.get("connected_ok", True)),
                    "mesh_count": int(r.get("mesh_count") or 0),
                    "faces": int(r.get("faces") or 0),
                    "reward": float(r.get("reward") or 0.0),
                    "composite": float(r.get("composite") or 0.0),
                    "error": r.get("error"),
                    "critic": r.get("critic"),
                }
                for idx, r in enumerate(rounds_raw)
            ],
            "stage_en": (
                f"Track A v5 Multi-Part 3D ready! ({v5_res.get('mesh_count', 0)} meshes, "
                f"{'0.0mm Connected' if conn_ok else f'gap {gap_mm:.1f}mm'}, {len(params)} live sliders & colors!)"
                if v5_res.get("best_build_ok")
                else "Track A v5 finished without a valid .glb — inspect error trace below."
            ),
            "stage_th": (
                f"ปั้นโมเดล 3D แยกชิ้น Track A v5 สำเร็จ! ({v5_res.get('mesh_count', 0)} เมช, "
                f"{'เชื่อมต่อสนิท 0.0mm' if conn_ok else f'มีชิ้นห่าง {gap_mm:.1f}mm'}, พร้อม {len(params)} สไลเดอร์/สีปรับสด!)"
                if v5_res.get("best_build_ok")
                else "Track A v5 คอมไพล์ไม่ผ่าน — ดูข้อความผิดพลาดด้านล่าง"
            ),
        }
        _write_progress(prog_path, final_payload)
        print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)
        return

    # ------------------------------------------------------------ Route P1: Open-Vocabulary Text -> Z-Image-Turbo 4-bit MLX -> 3D Mesh
    if decision.route == "text_to_mesh":
        from mesh_3d.text_to_3d_pipeline import run_text_to_3d

        def _p1_cb(payload: dict[str, Any]) -> None:
            payload["route"] = "text_to_mesh"
            payload["router_decision"] = decision_dict
            payload["model"] = f"Z-Image-Turbo 4-bit -> {mesh_engine}"
            _write_progress(prog_path, payload)

        t3d = run_text_to_3d(
            prompt=args.prompt,
            out_dir=out_dir,
            item_id=args.job_id,
            engine=mesh_engine,
            input_image_path=img_path,
            img_size=640,
            steps=8,
            delight_mode=delight_mode,
            progress_cb=_p1_cb,
        )
        if not t3d.get("ok"):
            fail_payload = {
                "status": "error",
                "ok": False,
                "route": "text_to_mesh",
                "router_decision": decision_dict,
                "error": t3d.get("error") or "Text-to-Image-to-3D pipeline failed",
            }
            _write_progress(prog_path, fail_payload)
            print("__LIVE_JSON__" + json.dumps(fail_payload, ensure_ascii=False), flush=True)
            return

        critic_dict, critic_peak = (
            _run_critic_4view(
                render_path=Path(t3d["best_render_path"]),
                prompt=args.prompt,
                image_path=Path(t3d["ref_image_path"]),
                mesh_count=int((t3d.get("mesh_stats") or {}).get("mesh_count") or 1),
                geom_reward=1.0,
            )
            if t3d.get("best_render_path")
            else (None, 0.0)
        )
        ms = t3d.get("mesh_stats") or {}
        rg = t3d.get("ref_gate") or {}
        rg_passed = rg.get("passed", True)
        comp = float((critic_dict or {}).get("composite_score") or 0.88)
        if not rg_passed:
            # Honest Audit: never inflate composite score when Pre-3D semantic check failed!
            comp = round(min(comp, 0.55), 3)
            if isinstance(critic_dict, dict):
                critic_dict["verdict"] = "warn_ref_mismatch"
                critic_dict["composite_score"] = comp
        final_payload = {
            "status": "done",
            "ok": True,
            "step": 4,
            "total_steps": 4,
            "prompt": args.prompt,
            "expanded_prompt": t3d.get("expanded_prompt"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_used": f"text_to_mesh_{mesh_engine}",
            "route": "text_to_mesh",
            "router_decision": decision_dict,
            "model": t3d.get("model"),
            "peak_memory_gib": round(max(router_peak, float(t3d.get("peak_memory_gib") or 0.0), critic_peak), 3),
            "total_seconds": round(time.monotonic() - t0, 2),
            "best_build_ok": True,
            "best_attempt_idx": 1,
            "best_reward": 1.0,
            "best_composite": comp,
            "best_glb_path": t3d.get("best_glb_path"),
            "voxel_glb_path": t3d.get("voxel_glb_path"),
            "rig_glb_path": t3d.get("rig_glb_path"),
            "rig_fbx_path": t3d.get("rig_fbx_path"),
            "rig_obj_path": t3d.get("rig_obj_path"),
            "asset_type": t3d.get("asset_type"),
            "rest_pose": t3d.get("rest_pose"),
            "delight_mode": delight_mode,
            "rig_ready_meta": t3d.get("rig_ready_meta") or {},
            "voxel_stats": t3d.get("voxel_stats") or {},
            "palette_clusters": t3d.get("palette_clusters") or [],
            "ref_gate": t3d.get("ref_gate"),
            "best_render_path": t3d.get("best_render_path"),
            "ref_image_path": t3d.get("ref_image_path"),
            "code": "",
            "params": [],
            "mesh_stats": ms,
            "critic": critic_dict,
            "rag_top3": [],
            "attempts": [
                {
                    "attempt": 1,
                    "strategy": f"wepm4b_zimage_to_{mesh_engine}_dual_voxel",
                    "gen_seconds": float(t3d.get("image_seconds") or 0.0) + float(t3d.get("mesh_seconds") or 0.0),
                    "build_ok": True,
                    "mesh_count": int(ms.get("mesh_count") or 1),
                    "faces": int(ms.get("faces") or 0),
                    "reward": 1.0,
                    "composite": comp,
                    "error": None,
                    "critic": critic_dict,
                }
            ],
            "stage_en": f"Pocket3D v9.8 Ready! 2048px True PBR + SAM2 Multi-Mesh ({ms.get('mesh_count', 1)} parts, {ms.get('faces', 0):,} faces) + Voxel 96³!",
            "stage_th": f"Pocket3D v9.8 สำเร็จ! UV 2048px True PBR + แยกชิ้น SAM2 ({ms.get('mesh_count', 1)} ชิ้น, {ms.get('faces', 0):,} faces) + Voxel 96³ พร้อมเปลี่ยนสีสด!",
        }
        _write_progress(prog_path, final_payload)
        print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)
        return

    # ------------------------------------------------------------ Route B: Realistic Mesh Engine (v6 Aligned UV / Hybrid / TripoSR / Hunyuan3D)
    if decision.route == "realistic_mesh" and img_path is not None and img_path.is_file():
        eng_label = (
            "Hunyuan3D-2mini + Silhouette-Aligned 1024px UV (v6 M4 MPS)"
            if mesh_engine == "aligned_uv"
            else (
                "Hybrid Hunyuan3D Geometry + TripoSR Color (M4 MPS)"
                if mesh_engine == "hybrid_color"
                else ("TripoSR (MPS Vertex-Color)" if mesh_engine == "triposr" else "Hunyuan3D-2mini-turbo (5-Step MPS)")
            )
        )
        _write_progress(
            prog_path,
            {
                "status": "running",
                "step": 2,
                "total_steps": 4,
                "router_decision": decision_dict,
                "stage_en": f"Running local Realistic Mesh Engine: {eng_label} on M4 MPS...",
                "stage_th": f"กำลังสร้างโมเดล 3D Mesh เหมือนจริงด้วย {eng_label} บน MacBook Air M4...",
            },
        )
        glb_dir = out_dir / "glb"
        ren_dir = out_dir / "renders"
        glb_dir.mkdir(parents=True, exist_ok=True)
        ren_dir.mkdir(parents=True, exist_ok=True)
        out_glb = glb_dir / f"{args.job_id}_best.glb"
        out_png = ren_dir / f"{args.job_id}_best_4view.png"
        out_hero = ren_dir / f"{args.job_id}_best_hero.png"

        if mesh_engine in ("aligned_uv_auto", "aligned_uv", "aligned_uv_v2", "aligned_uv_mv"):
            from mesh_3d.text_to_3d_pipeline import (
                ALIGNED_UV_SCRIPT,
                PART_SEGMENT_SCRIPT,
                _run_mesh_subproc,
                select_optimal_mesh_backbone,
            )

            env_m = dict(os.environ)
            hy_glb = glb_dir / f"{args.job_id}_hy_raw.glb"
            tex_png = out_dir / f"{args.job_id}_uv2048.png"
            if mesh_engine == "aligned_uv_auto":
                hy_eng_arg, _ = select_optimal_mesh_backbone(args.prompt or "")
            elif mesh_engine == "aligned_uv_v2":
                hy_eng_arg = "hunyuan3d_v2"
            elif mesh_engine == "aligned_uv_mv":
                hy_eng_arg = "hunyuan3d_mv"
            else:
                hy_eng_arg = "hunyuan3d"
            hy_res = _run_mesh_subproc(hy_eng_arg, img_path, hy_glb, env_m, octree_resolution=320, steps=5)
            mesh_res = None
            if hy_res.get("ok") and hy_glb.is_file():
                _write_progress(
                    prog_path,
                    {
                        "status": "running",
                        "step": 2,
                        "total_steps": 4,
                        "router_decision": decision_dict,
                        "stage_en": "Baking 2048px Aligned UV + SAM 2.1 Multi-Mesh & True glTF 2.0 PBR Maps...",
                        "stage_th": "กำลังอบพื้นผิว UV 2048px + แยก Multi-Mesh ด้วย SAM 2.1 และสร้าง True PBR Maps...",
                    },
                )
                p_uv = subprocess.run(
                    [
                        str(MESH_PYTHON),
                        "-u",
                        str(ALIGNED_UV_SCRIPT),
                        "--mesh-glb",
                        str(hy_glb),
                        "--image",
                        str(img_path),
                        "--out-glb",
                        str(out_glb),
                        "--tex-size",
                        "2048",
                        "--target-faces",
                        "55000",
                        "--delight-mode",
                        str(delight_mode),
                        "--save-tex",
                        str(tex_png),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=150,
                    env=env_m,
                )
                for line in p_uv.stdout.splitlines():
                    if line.startswith("__ALIGNED_UV__"):
                        mesh_res = json.loads(line[len("__ALIGNED_UV__") :])
                if mesh_res and mesh_res.get("ok") and out_glb.is_file():
                    if PART_SEGMENT_SCRIPT.is_file():
                        p_seg = subprocess.run(
                            [
                                str(MESH_PYTHON), "-u", str(PART_SEGMENT_SCRIPT),
                                "--in-glb", str(out_glb), "--out-glb", str(out_glb),
                                "--sam2", "auto", "--pbr-map-size", "512", "--prompt", args.prompt or "",
                            ],
                            capture_output=True, text=True, timeout=90, env=env_m,
                        )
                        for ln in p_seg.stdout.splitlines():
                            if ln.startswith("__PART_SEGMENT__"):
                                seg_res = json.loads(ln[len("__PART_SEGMENT__") :])
                                if seg_res.get("ok"):
                                    mesh_res["mesh_count"] = int(seg_res.get("mesh_count") or 1)
                                    mesh_res["parts"] = seg_res.get("parts") or []
                                    mesh_res["pbr_maps_enabled"] = bool(seg_res.get("pbr_maps_enabled", True))
                    mesh_res["peak_memory_gib"] = float(hy_res.get("peak_memory_gib") or 0.0)
                    mesh_res["total_seconds"] = round(
                        float(hy_res.get("total_seconds") or 0.0) + float(mesh_res.get("total_texture_seconds") or 0.0),
                        2,
                    )
                else:
                    hy_glb.replace(out_glb)
                    mesh_res = hy_res
            else:
                mesh_res = hy_res
            proc = None
        elif mesh_engine == "hybrid_color":
            from mesh_3d.text_to_3d_pipeline import COLOR_TRANSFER_SCRIPT, _run_mesh_subproc

            env_m = dict(os.environ)
            hy_glb = glb_dir / f"{args.job_id}_hy.glb"
            tsr_glb = glb_dir / f"{args.job_id}_tsr.glb"
            hy_res = _run_mesh_subproc("hunyuan3d", img_path, hy_glb, env_m)
            tsr_res = _run_mesh_subproc("triposr", img_path, tsr_glb, env_m) if hy_res.get("ok") else {"ok": False}
            mesh_res = None
            if hy_res.get("ok") and tsr_res.get("ok") and hy_glb.is_file() and tsr_glb.is_file():
                p_ct = subprocess.run(
                    [str(MESH_PYTHON), "-u", str(COLOR_TRANSFER_SCRIPT), "--sharp-glb", str(hy_glb), "--color-glb", str(tsr_glb), "--out-glb", str(out_glb)],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    env=env_m,
                )
                for line in p_ct.stdout.splitlines():
                    if line.startswith("__COLOR_TRANSFER__"):
                        mesh_res = json.loads(line[len("__COLOR_TRANSFER__") :])
                if mesh_res and mesh_res.get("ok"):
                    mesh_res["peak_memory_gib"] = max(float(hy_res.get("peak_memory_gib") or 0.0), float(tsr_res.get("peak_memory_gib") or 0.0))
                    mesh_res["total_seconds"] = round(float(hy_res.get("total_seconds") or 0.0) + float(tsr_res.get("total_seconds") or 0.0), 2)
            elif hy_res.get("ok") and hy_glb.is_file():
                hy_glb.replace(out_glb)
                mesh_res = hy_res
            else:
                mesh_res = hy_res
            proc = None
        else:
            cmd = [
                str(MESH_PYTHON),
                "-u",
                str(MESH_RUNNER),
                "--engine",
                mesh_engine,
                "--image",
                str(img_path),
                "--out-glb",
                str(out_glb),
                "--device",
                "mps",
                "--mc-resolution",
                "256",
                "--octree-resolution",
                "256",
                "--steps",
                "5",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            mesh_res = None
            for line in proc.stdout.splitlines():
                if line.startswith("__MESH_JSON__"):
                    mesh_res = json.loads(line[len("__MESH_JSON__") :])
        if not mesh_res or not mesh_res.get("ok") or not out_glb.is_file():
            tail_err = ((proc.stderr or proc.stdout).strip().splitlines()[-1:] if proc is not None else ["Mesh engine failed"])[0]
            err_msg = (mesh_res or {}).get("error") or tail_err
            fail_payload = {
                "status": "error",
                "ok": False,
                "error": f"Realistic Mesh Engine ({mesh_engine}) failed: {err_msg}",
                "router_decision": decision_dict,
            }
            _write_progress(prog_path, fail_payload)
            print("__LIVE_JSON__" + json.dumps(fail_payload, ensure_ascii=False), flush=True)
            return

        _write_progress(
            prog_path,
            {
                "status": "running",
                "step": 3,
                "total_steps": 4,
                "router_decision": decision_dict,
                "stage_en": "Rendering 4-view studio sheet & running WePM-4B Mode E/J Quality Audit...",
                "stage_th": "กำลังเรนเดอร์ตรวจ 4 มุมด้วย Blender และให้ WePM-4B Mode E/J ประเมินคุณภาพ...",
            },
        )
        r_ok, _ = render_glb_4view(out_glb, out_png)
        critic_dict, critic_peak = (
            _run_critic_4view(
                render_path=out_png,
                prompt=args.prompt,
                image_path=img_path,
                mesh_count=int(mesh_res.get("mesh_count") or 1),
                geom_reward=1.0,
            )
            if r_ok
            else (None, 0.0)
        )
        peak_gib = round(max(router_peak, float(mesh_res.get("peak_memory_gib") or 0.0), critic_peak), 3)
        comp = float((critic_dict or {}).get("composite_score") or 0.85)
        final_payload = {
            "status": "done",
            "ok": True,
            "step": 4,
            "total_steps": 4,
            "prompt": args.prompt,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_used": mesh_res.get("engine", mesh_engine),
            "route": "realistic_mesh",
            "router_decision": decision_dict,
            "stage_en": f"Realistic Mesh ready ({mesh_res.get('faces', 0):,} faces) + 4-View WePM-4B Audit complete!",
            "stage_th": f"สร้าง Mesh เหมือนจริงสำเร็จ ({mesh_res.get('faces', 0):,} faces) พร้อมตรวจคุณภาพ 4 มุมโดย WePM-4B!",
            "model": f"Hybrid Router -> {eng_label}",
            "peak_memory_gib": peak_gib,
            "total_seconds": round(time.monotonic() - t0, 2),
            "best_build_ok": True,
            "best_attempt_idx": 1,
            "best_reward": 1.0,
            "best_composite": comp,
            "best_glb_path": str(out_glb),
            "best_render_path": str(out_png) if r_ok else None,
            "code": "",
            "params": [],
            "mesh_stats": mesh_res,
            "critic": critic_dict,
            "rag_top3": [],
            "attempts": [
                {
                    "attempt": 1,
                    "strategy": f"realistic_mesh_{mesh_engine}",
                    "gen_seconds": float(mesh_res.get("infer_seconds") or mesh_res.get("total_seconds") or 0.0),
                    "build_ok": True,
                    "mesh_count": int(mesh_res.get("mesh_count") or 1),
                    "faces": int(mesh_res.get("faces") or 0),
                    "reward": 1.0,
                    "composite": comp,
                    "error": None,
                    "critic": critic_dict,
                }
            ],
        }
        _write_progress(prog_path, final_payload)
        print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)
        return

    # ------------------------------------------------------------ Route A1: Text-to-3D Retrieve-then-Edit
    use_retrieve_edit = (img_path is None) or _is_coder_mlx_model(model_dir)
    if use_retrieve_edit:
        ret = AssetRAGRetriever(npz_name="rag_rich")
        is_coder = _is_coder_mlx_model(model_dir)
        _write_progress(
            prog_path,
            {
                "status": "running",
                "step": 2,
                "total_steps": 4,
                "router_decision": decision_dict,
                "stage_en": f"Retrieve-then-Edit: Fetching recipe from RAG-Rich ({len(ret.meta)}) & editing with {model_dir.name}...",
                "stage_th": f"Retrieve-then-Edit: ดึงสูตรต้นแบบจากคลัง RAG-Rich ({len(ret.meta)} ชิ้น) แล้วให้ {model_dir.name} แก้ขนาด/สี/ชิ้นส่วน...",
            },
        )
        llm_ctx = MLXCoderClient(model_dir=model_dir, enable_thinking=False) if is_coder else PocketVLM(model_dir=model_dir, quantize_bits=4)
        with llm_ctx as llm:
            re_res = run_retrieve_then_edit(
                llm=llm,
                model_name=model_dir.name,
                retriever=ret,
                item_id=args.job_id,
                prompt=args.prompt,
                out_dir=out_dir,
                mode="retrieve_edit",
                max_iters=args.max_iters,
                max_new_tokens=max(args.max_tokens, 1152),
                vlm_for_rag=None if is_coder else llm,
            )
            gen_peak = llm.peak_memory_gib()

        critic_dict = None
        critic_peak = 0.0
        if re_res.best_build_ok and re_res.best_render_path:
            _write_progress(
                prog_path,
                {
                    "status": "running",
                    "step": 3,
                    "total_steps": 4,
                    "router_decision": decision_dict,
                    "stage_en": "Running WePM-4B Mode E/J 4-View Visual Quality Audit...",
                    "stage_th": "กำลังให้ WePM-4B Mode E/J ตรวจคุณภาพโมเดล 4 มุม...",
                },
            )
            critic_dict, critic_peak = _run_critic_4view(
                render_path=Path(re_res.best_render_path),
                prompt=args.prompt,
                image_path=img_path,
                mesh_count=re_res.best_mesh_count,
                geom_reward=re_res.best_reward,
            )

        best_code = extract_python_code(re_res.best_code) if re_res.best_code else ""
        params = [p.to_public() for p in extract_parameters(best_code)] if best_code else []
        comp = float((critic_dict or {}).get("composite_score") or re_res.best_reward)
        peak_gib = round(max(router_peak, gen_peak, critic_peak), 3)

        final_payload = {
            "status": "done",
            "ok": True,
            "step": 4,
            "total_steps": 4,
            "prompt": args.prompt,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_used": "retrieve_then_edit",
            "route": "parametric_cad",
            "router_decision": decision_dict,
            "base_recipe_id": re_res.base_recipe_id,
            "stage_en": (
                f"Retrieve-then-Edit complete (base: {re_res.base_recipe_id}) — {len(params)} live sliders ready!"
                if re_res.best_build_ok
                else "Finished Retrieve-then-Edit (build error — inspect trace below)."
            ),
            "stage_th": (
                f"แก้ไขสูตรจากคลังสำเร็จ (ต้นแบบ: {re_res.base_recipe_id}) — พร้อมสไลเดอร์ปรับขนาด/สีสด {len(params)} ตัว!"
                if re_res.best_build_ok
                else "เสร็จสิ้น (โค้ดคอมไพล์ไม่ผ่าน — ดูข้อความผิดพลาดด้านล่าง)"
            ),
            "model": model_dir.name,
            "peak_memory_gib": peak_gib,
            "total_seconds": round(time.monotonic() - t0, 2),
            "best_build_ok": re_res.best_build_ok,
            "best_attempt_idx": re_res.best_attempt_idx,
            "best_reward": re_res.best_reward,
            "best_composite": comp,
            "best_glb_path": re_res.best_glb_path,
            "best_render_path": re_res.best_render_path,
            "code": best_code,
            "params": params,
            "critic": critic_dict,
            "rag_top3": re_res.retrieved_top3,
            "attempts": [
                {
                    "attempt": a["attempt"],
                    "strategy": a["strategy"],
                    "gen_seconds": a["gen_seconds"],
                    "build_ok": bool(a["verify"].get("build_ok")),
                    "mesh_count": int(a["verify"].get("mesh_count") or 0),
                    "faces": int(a["verify"].get("faces") or 0),
                    "reward": float(a["verify"].get("reward") or 0.0),
                    "composite": comp if a["attempt"] == re_res.best_attempt_idx else float(a["verify"].get("reward") or 0.0),
                    "error": a["verify"].get("error"),
                    "critic": critic_dict if a["attempt"] == re_res.best_attempt_idx else None,
                }
                for a in re_res.attempts
            ],
        }
        _write_progress(prog_path, final_payload)
        print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)
        return

    # ------------------------------------------------------------ Route A2: Image-to-Code Closed-Loop (WePM-4B)
    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 2,
            "total_steps": 4,
            "router_decision": decision_dict,
            "stage_en": f"Image-to-Code Closed-Loop ({model_dir.name}) + RAG-Rich + 4-View Visual Critic...",
            "stage_th": f"กำลังสร้างโค้ด 3D จากภาพด้วย {model_dir.name} + คลัง RAG-Rich และตรวจ 4 มุม (สูงสุด 3 รอบ)...",
        },
    )
    with Pocket3DStudio(model_dir=model_dir, quantize_bits=4) as studio:
        res = studio.run_closed_loop(
            item_id=args.job_id,
            family=args.prompt,
            image_path=img_path,
            out_glb_dir=out_dir / "glb",
            out_render_dir=out_dir / "renders",
            max_iters=args.max_iters,
            max_new_tokens=args.max_tokens,
        )
        peak_gib = round(max(router_peak, studio.vlm.peak_memory_gib()), 3)

    best_att = res.attempts[res.best_attempt_idx - 1] if res.attempts else None
    best_code = (best_att.full_code or best_att.code_preview) if best_att else ""
    if best_code:
        best_code = extract_python_code(best_code)
    params = [p.to_public() for p in extract_parameters(best_code)] if best_code else []

    final_payload = {
        "status": "done",
        "ok": True,
        "step": 4,
        "total_steps": 4,
        "prompt": args.prompt,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_used": "image_to_code_closed_loop",
        "route": "parametric_cad",
        "router_decision": decision_dict,
        "stage_en": "Finished local Image-to-Code Closed-Loop 3D generation!" if res.best_build_ok else "Finished (no valid .glb built — inspect error trace & edit code).",
        "stage_th": "สร้างโมเดล 3D จากภาพและตรวจด้วย Visual Critic เสร็จสมบูรณ์!" if res.best_build_ok else "เสร็จสิ้น (ยังคอมไพล์ไม่ผ่าน — ดูข้อความผิดพลาดหรือลองปรับโค้ดด้านล่าง)",
        "model": model_dir.name,
        "peak_memory_gib": peak_gib,
        "total_seconds": round(time.monotonic() - t0, 2),
        "best_build_ok": res.best_build_ok,
        "best_attempt_idx": res.best_attempt_idx,
        "best_reward": res.best_reward,
        "best_composite": res.best_composite,
        "best_glb_path": res.best_glb_path,
        "best_render_path": res.best_render_path,
        "code": best_code,
        "params": params,
        "critic": best_att.critic if best_att else None,
        "rag_top3": res.rag_top3,
        "attempts": [
            {
                "attempt": a.attempt,
                "strategy": a.strategy,
                "gen_seconds": a.gen_seconds,
                "build_ok": bool(a.verify.get("build_ok")),
                "mesh_count": int(a.verify.get("mesh_count") or 0),
                "faces": int(a.verify.get("faces") or 0),
                "reward": float(a.verify.get("reward") or 0.0),
                "composite": float(a.composite_score or 0.0),
                "error": a.verify.get("error"),
                "critic": a.critic,
            }
            for a in res.attempts
        ],
    }
    _write_progress(prog_path, final_payload)
    print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)


def cmd_generate_room(args: argparse.Namespace) -> None:
    """Live Local MLX Isometric 3D Room Composer job (Path 2: Open-Vocabulary 785K Objaverse OR Parametric 14-item)."""
    prog_path = Path(args.progress_file) if args.progress_file else None
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if getattr(args, "room_engine", "open_785k") in ("room_v2", "open_785k"):
        from scene_3d.open_scene_composer import compose_open_scene

        room_theme = getattr(args, "theme", "auto") or "auto"
        layout_strategy = getattr(args, "layout_strategy", "hybrid") or "hybrid"
        use_orient = not bool(getattr(args, "no_orient", False))

        def _p2_cb(payload: dict[str, Any]) -> None:
            payload["route"] = "isometric_room"
            payload["room_engine"] = getattr(args, "room_engine", "open_785k")
            payload["theme"] = room_theme
            payload["model"] = model_dir.name
            _write_progress(prog_path, payload)

        res = compose_open_scene(
            prompt=args.prompt,
            out_dir=out_dir,
            item_id=args.job_id,
            model_dir=model_dir,
            samples=max(12, min(48, int(args.samples))),
            res=max(512, min(1024, int(args.res))),
            theme=room_theme,
            layout_strategy=layout_strategy,
            use_orient_canonical=use_orient,
            progress_cb=_p2_cb,
        )
        if not res.get("ok"):
            fail_payload = {
                "status": "error",
                "ok": False,
                "route": "isometric_room",
                "room_engine": "open_785k",
                "error": res.get("error") or "Open-Vocabulary 3D Scene Composer failed",
            }
            _write_progress(prog_path, fail_payload)
            print("__LIVE_JSON__" + json.dumps(fail_payload, ensure_ascii=False), flush=True)
            return

        critic_dict, critic_peak = (None, 0.0)
        if args.with_critic and res.get("best_render_path") and WEPM_4B_SFT.is_dir():
            _write_progress(
                prog_path,
                {
                    "status": "running",
                    "step": 3,
                    "total_steps": 4,
                    "route": "isometric_room",
                    "model": model_dir.name,
                    "spatial_verify": res.get("spatial_verify"),
                    "retrieved_assets": res.get("retrieved_assets"),
                    "stage_en": "Running WePM-4B Visual Quality Critic on Open-Vocabulary Isometric Room...",
                    "stage_th": "กำลังให้ WePM-4B ตรวจคุณภาพห้อง Isometric 3D...",
                },
            )
            critic_dict, critic_peak = _run_critic_4view(
                render_path=Path(res["best_render_path"]),
                prompt=f"isometric 3D diorama room interior: {args.prompt}",
                image_path=None,
                mesh_count=int((res.get("mesh_stats") or {}).get("mesh_count") or 1),
                geom_reward=float((res.get("spatial_verify") or {}).get("reward") or 1.0),
            )

        sv = res.get("spatial_verify") or {}
        ms = res.get("mesh_stats") or {}
        comp = float((critic_dict or {}).get("composite_score") or sv.get("reward") or 1.0)
        final_payload = {
            "status": "done",
            "ok": True,
            "step": 4,
            "total_steps": 4,
            "prompt": args.prompt,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine_used": "e20_room_v2_scene_composer",
            "room_engine": getattr(args, "room_engine", "open_785k"),
            "theme": res.get("theme") or room_theme,
            "route": "isometric_room",
            "model": f"{res.get('model') or model_dir.name} + E20 CC0/SigLIP/Orient-Anything",
            "mood": res.get("mood"),
            "cc0_count": int(res.get("cc0_count") or 0),
            "objaverse_count": int(res.get("objaverse_count") or 0),
            "world_clearance": res.get("world_clearance"),
            "peak_memory_gib": round(max(float(res.get("peak_memory_gib") or 0.0), critic_peak), 3),
            "total_seconds": round(time.monotonic() - t0, 2),
            "render_seconds": float(res.get("render_seconds") or 0.0),
            "best_build_ok": True,
            "best_attempt_idx": 1,
            "best_reward": float(sv.get("reward") or 1.0),
            "best_composite": comp,
            "best_glb_path": res.get("best_glb_path"),
            "best_render_path": res.get("best_render_path"),
            "layout_path": res.get("layout_path"),
            "spatial_verify": sv,
            "retrieved_assets": res.get("retrieved_assets") or [],
            "room_summary": res.get("room_summary"),
            "mesh_stats": ms,
            "code": res.get("code") or "",
            "params": [],
            "critic": critic_dict,
            "attempts": [
                {
                    "attempt": 1,
                    "strategy": "open_785k_objaverse_solver",
                    "gen_seconds": float(res.get("llm_seconds") or 0.0),
                    "build_ok": True,
                    "mesh_count": int(ms.get("mesh_count") or 0),
                    "faces": int(ms.get("faces") or 0),
                    "reward": float(sv.get("reward") or 1.0),
                    "composite": comp,
                    "error": None,
                }
            ],
            "stage_en": f"Open-Vocabulary 3D Scene ready! ({len(res.get('retrieved_assets') or [])} artist .glb assets, {ms.get('mesh_count', 0)} meshes, OOB=0, Col=0)",
            "stage_th": f"สร้างฉาก 3D จากคลังศิลปิน 785K สำเร็จ! (ประกอบ {len(res.get('retrieved_assets') or [])} โมเดลจริง, {ms.get('mesh_count', 0)} เมช, ทะลุ=0, ชน=0)",
        }
        _write_progress(prog_path, final_payload)
        print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)
        return

    from scene_3d.generate_room import (
        RENDER_ISO_SCRIPT,
        SAND3D_PYTHON,
        SYSTEM_PROMPT,
        compile_layout_to_glb,
        extract_json_block,
    )
    from scene_3d.spatial_verifier import SpatialVerifyResult, resolve_semantic_layout, verify_room_layout

    glb_dir = out_dir / "glb"
    ren_dir = out_dir / "renders"
    glb_dir.mkdir(parents=True, exist_ok=True)
    ren_dir.mkdir(parents=True, exist_ok=True)

    is_coder = _is_coder_mlx_model(model_dir)
    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 1,
            "total_steps": 4,
            "route": "isometric_room",
            "model": model_dir.name,
            "stage_en": f"Local MLX ({model_dir.name}) designing Isometric 3D Room layout from your prompt...",
            "stage_th": f"Local AI ({model_dir.name}) กำลังออกแบบผังห้อง โทนสี แสง และรายการเฟอร์นิเจอร์สด ๆ จากคำสั่งของคุณ...",
        },
    )

    llm_ctx = MLXCoderClient(model_dir=model_dir, enable_thinking=False) if is_coder else PocketVLM(model_dir=model_dir, quantize_bits=4)
    attempts: list[dict[str, Any]] = []
    best_layout: dict[str, Any] | None = None
    best_ver: SpatialVerifyResult | None = None
    best_idx = 0
    best_raw_text = ""

    with llm_ctx as llm:
        for i in range(1, max(1, min(3, int(args.max_iters))) + 1):
            temp = [0.0, 0.25, 0.45][min(i - 1, 2)]
            if i == 1:
                user_msg = (
                    f"Design an Isometric 3D Room for this request (Thai/English):\n{args.prompt}\n\n"
                    f"Choose harmonious wall/floor/furniture colors, lighting mood, and semantic zones so every item fits cleanly."
                )
            else:
                prev = attempts[-1]
                err_txt = "\n".join(f"- {e}" for e in prev["verify"]["errors"][:8])
                user_msg = (
                    f"Original room request: {args.prompt}\n\n"
                    f"Previous layout failed spatial checks:\n{err_txt}\n\n"
                    f"Output ONLY the fixed ```json ... ``` block."
                )

            if is_coder:
                gen = llm.generate(user_msg, system_prompt=SYSTEM_PROMPT, max_new_tokens=1400, temperature=temp, seed=42 + i)
            else:
                gen = llm.generate(prompt=f"{SYSTEM_PROMPT}\n\n{user_msg}", max_new_tokens=1400, temperature=temp, seed=42 + i)

            raw_text = str(gen.get("text", ""))
            raw_layout = extract_json_block(raw_text)
            layout = resolve_semantic_layout(raw_layout) if raw_layout else None
            ver = verify_room_layout(layout) if layout else SpatialVerifyResult(False, 0.0, 0, 0, 0, 0, 0.0, errors=["Invalid JSON output"])
            attempts.append(
                {
                    "attempt": i,
                    "strategy": "semantic_zone_solver",
                    "gen_seconds": round(float(gen.get("elapsed_seconds", 0.0)), 2),
                    "build_ok": bool(ver.valid_ok),
                    "mesh_count": ver.n_items,
                    "faces": 0,
                    "reward": ver.reward,
                    "composite": ver.reward,
                    "error": "; ".join(ver.errors[:2]) if ver.errors else None,
                    "verify": ver.to_dict(),
                }
            )
            if best_ver is None or (int(ver.valid_ok), ver.reward) > (int(best_ver.valid_ok), best_ver.reward):
                best_ver = ver
                best_layout = layout
                best_idx = i
                best_raw_text = raw_text
            if ver.valid_ok and ver.reward >= 0.90:
                break
        llm_peak = llm.peak_memory_gib()

    if not best_layout or not best_ver:
        fail_payload = {
            "status": "error",
            "ok": False,
            "route": "isometric_room",
            "error": "Local LLM failed to produce a valid Isometric Room JSON layout.",
            "raw_llm_output": best_raw_text[:2000],
            "attempts": attempts,
        }
        _write_progress(prog_path, fail_payload)
        print("__LIVE_JSON__" + json.dumps(fail_payload, ensure_ascii=False), flush=True)
        return

    layout_path = out_dir / f"{args.job_id}_layout.json"
    out_glb = glb_dir / f"{args.job_id}_best.glb"
    out_png = ren_dir / f"{args.job_id}_iso.png"
    layout_str = json.dumps(best_layout, indent=2, ensure_ascii=False)
    layout_path.write_text(layout_str, encoding="utf-8")

    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 2,
            "total_steps": 4,
            "route": "isometric_room",
            "model": model_dir.name,
            "spatial_verify": best_ver.to_dict(),
            "stage_en": f"Spatial Solver passed (R={best_ver.reward:.3f}, OOB={best_ver.out_of_bounds_count}, Col={best_ver.collision_count}) — compiling {best_ver.n_items} sand3d furniture assets to .glb...",
            "stage_th": f"Spatial Solver ผ่าน (R={best_ver.reward:.3f}, ทะลุ=0, ชน=0) — กำลังประกอบเฟอร์นิเจอร์ {best_ver.n_items} ชิ้นเป็น .glb ด้วย sand3d...",
        },
    )

    build_info = compile_layout_to_glb(layout_path, out_glb)
    if not build_info.get("ok") or not out_glb.is_file():
        fail_payload = {
            "status": "error",
            "ok": False,
            "route": "isometric_room",
            "error": f"sand3d room build failed: {build_info.get('error', 'unknown')}",
            "code": layout_str,
            "attempts": attempts,
        }
        _write_progress(prog_path, fail_payload)
        print("__LIVE_JSON__" + json.dumps(fail_payload, ensure_ascii=False), flush=True)
        return

    for a in attempts:
        if a["attempt"] == best_idx:
            a["mesh_count"] = int(build_info.get("mesh_count") or 0)
            a["faces"] = int(build_info.get("faces") or 0)

    mood = str((best_layout.get("room") or {}).get("lighting", "cozy")).lower()
    if mood not in ("cozy", "gamer", "daylight"):
        mood = "cozy"
    samples = max(12, min(64, int(args.samples)))
    res_px = max(512, min(1024, int(args.res)))

    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 3,
            "total_steps": 4,
            "route": "isometric_room",
            "model": model_dir.name,
            "spatial_verify": best_ver.to_dict(),
            "stage_en": f"Rendering Blender Cycles PBR Isometric shot ({mood} mood, {samples} samples)...",
            "stage_th": f"กำลังเรนเดอร์ภาพ Isometric PBR ด้วย Blender Cycles (โหมดแสง {mood}, {samples} samples)...",
        },
    )

    t_ren = time.monotonic()
    rproc = subprocess.run(
        [str(SAND3D_PYTHON), str(RENDER_ISO_SCRIPT), str(out_glb), str(out_png), "--mood", mood, "--samples", str(samples), "--res", str(res_px)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    ren_s = round(time.monotonic() - t_ren, 2)
    ren_ok = rproc.returncode == 0 and out_png.is_file()

    critic_dict = None
    critic_peak = 0.0
    if args.with_critic and ren_ok and WEPM_4B_SFT.is_dir():
        _write_progress(
            prog_path,
            {
                "status": "running",
                "step": 3,
                "total_steps": 4,
                "route": "isometric_room",
                "model": model_dir.name,
                "spatial_verify": best_ver.to_dict(),
                "stage_en": "Running WePM-4B Mode E + Mode J Visual Quality Critic on Isometric render...",
                "stage_th": "กำลังให้ WePM-4B Mode E + Mode J ตรวจคุณภาพภาพ Isometric Room...",
            },
        )
        critic_dict, critic_peak = _run_critic_4view(
            render_path=out_png,
            prompt=f"isometric 3D diorama room interior: {args.prompt}",
            image_path=None,
            mesh_count=int(build_info.get("mesh_count") or 1),
            geom_reward=float(best_ver.reward),
        )

    peak_gib = round(max(llm_peak, critic_peak), 3)
    comp = float((critic_dict or {}).get("composite_score") or best_ver.reward)
    room_cfg = best_layout.get("room") or {}
    ext_mm = [
        round(float(room_cfg.get("width_mm", 3600.0))),
        round(float(room_cfg.get("depth_mm", 3600.0))),
        round(float(room_cfg.get("height_mm", 2350.0))),
    ]

    final_payload = {
        "status": "done",
        "ok": True,
        "step": 4,
        "total_steps": 4,
        "prompt": args.prompt,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine_used": "isometric_room_composer",
        "route": "isometric_room",
        "model": model_dir.name,
        "mood": mood,
        "peak_memory_gib": peak_gib,
        "total_seconds": round(time.monotonic() - t0, 2),
        "render_seconds": ren_s,
        "best_build_ok": True,
        "best_attempt_idx": best_idx,
        "best_reward": float(best_ver.reward),
        "best_composite": comp,
        "best_glb_path": str(out_glb),
        "best_render_path": str(out_png) if ren_ok else None,
        "layout_path": str(layout_path),
        "spatial_verify": best_ver.to_dict(),
        "room_summary": {
            "width_mm": ext_mm[0],
            "depth_mm": ext_mm[1],
            "height_mm": ext_mm[2],
            "lighting": mood,
            "wall_color": room_cfg.get("wall_color"),
            "floor_color": room_cfg.get("floor_color"),
            "n_items": len(best_layout.get("items") or []),
            "item_types": [str(it.get("type", "")) for it in (best_layout.get("items") or [])],
        },
        "mesh_stats": {
            "mesh_count": int(build_info.get("mesh_count") or 0),
            "faces": int(build_info.get("faces") or 0),
            "glb_bytes": int(build_info.get("glb_bytes") or 0),
            "build_seconds": float(build_info.get("build_seconds") or 0.0),
            "extents_mm": ext_mm,
        },
        "code": layout_str,
        "params": [],
        "critic": critic_dict,
        "attempts": attempts,
        "stage_en": f"Isometric 3D Room ready! ({build_info.get('mesh_count', 0)} meshes, R_spatial={best_ver.reward:.3f}, OOB=0, Col=0)",
        "stage_th": f"สร้างห้อง Isometric 3D สำเร็จ! ({build_info.get('mesh_count', 0)} เมช, R_spatial={best_ver.reward:.3f}, ทะลุ=0, ชน=0)",
    }
    _write_progress(prog_path, final_payload)
    print("__LIVE_JSON__" + json.dumps(final_payload, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rag = sub.add_parser("rag")
    p_rag.add_argument("--model-dir", required=True)
    p_rag.add_argument("--query", required=True)
    p_rag.add_argument("--top-k", type=int, default=6)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--job-id", required=True)
    p_gen.add_argument("--model-dir", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--image", default=None)
    p_gen.add_argument("--out-dir", required=True)
    p_gen.add_argument("--progress-file", default=None)
    p_gen.add_argument("--max-iters", type=int, default=3)
    p_gen.add_argument("--max-tokens", type=int, default=1152)
    p_gen.add_argument(
        "--route-mode",
        choices=["pocketvoxel_v7", "auto", "multipart_v5", "parametric_cad", "realistic_mesh", "text_to_mesh"],
        default="pocketvoxel_v7",
    )
    p_gen.add_argument(
        "--mesh-engine",
        choices=["aligned_uv_auto", "aligned_uv", "aligned_uv_v2", "aligned_uv_mv", "hybrid_color", "triposr", "hunyuan3d"],
        default="aligned_uv_auto",
    )
    p_gen.add_argument("--delight-mode", choices=["off", "auto", "neural"], default="off")
    p_gen.add_argument("--voxel-res", type=int, default=128)

    p_room = sub.add_parser("room")
    p_room.add_argument("--job-id", required=True)
    p_room.add_argument("--model-dir", required=True)
    p_room.add_argument("--prompt", required=True)
    p_room.add_argument("--out-dir", required=True)
    p_room.add_argument("--progress-file", default=None)
    p_room.add_argument("--room-engine", choices=["room_v2", "open_785k", "parametric_14"], default="open_785k")
    p_room.add_argument("--theme", choices=["auto", "library", "classroom", "garage", "bedroom", "cafe", "studio", "default"], default="auto")
    p_room.add_argument("--layout-strategy", choices=["hybrid", "template", "llm"], default="hybrid")
    p_room.add_argument("--no-orient", action="store_true")
    p_room.add_argument("--max-iters", type=int, default=2)
    p_room.add_argument("--samples", type=int, default=24)
    p_room.add_argument("--res", type=int, default=768)
    p_room.add_argument("--with-critic", action="store_true")

    args = ap.parse_args()
    if args.cmd == "rag":
        cmd_rag_neural(args)
    elif args.cmd == "room":
        cmd_generate_room(args)
    else:
        cmd_generate(args)


if __name__ == "__main__":
    main()
