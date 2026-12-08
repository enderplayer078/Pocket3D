"""Subprocess bridge run inside `.venvs/wepm-mlx` for Live Studio Neural Mode E RAG & Local Closed-Loop Generation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.wepm_client import PocketVLM  # noqa: E402
from rag_3d.retriever import AssetRAGRetriever  # noqa: E402
from studio.parametric import extract_parameters  # noqa: E402
from studio.pocket3d_studio import Pocket3DStudio  # noqa: E402
from verifier.verify_sand3d import extract_python_code  # noqa: E402


def _write_progress(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cmd_rag_neural(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    npz_name = "auto_4b" if "4b" in model_dir.name.lower() else "simready_wepm2b.npz"
    ret = AssetRAGRetriever(npz_name=npz_name)
    t0 = time.monotonic()
    with PocketVLM(model_dir=model_dir, quantize_bits=4) as vlm:
        hits = ret.retrieve(vlm, text=args.query, top_k=args.top_k, max_code_chars=4000)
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


def cmd_generate(args: argparse.Namespace) -> None:
    prog_path = Path(args.progress_file) if args.progress_file else None
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = Path(args.image) if args.image else None

    _write_progress(
        prog_path,
        {
            "status": "running",
            "step": 1,
            "total_steps": 4,
            "stage_en": f"Loading local 4-bit MLX model ({model_dir.name})...",
            "stage_th": f"กำลังโหลดโมเดล 4-bit MLX ในเครื่อง ({model_dir.name})...",
        },
    )

    t0 = time.monotonic()
    with Pocket3DStudio(model_dir=model_dir, quantize_bits=4) as studio:
        _write_progress(
            prog_path,
            {
                "status": "running",
                "step": 2,
                "total_steps": 4,
                "stage_en": "Searching 3D Asset RAG + writing & compiling sand3d code locally...",
                "stage_th": "กำลังค้นหาคลัง 3D RAG + เขียนโค้ด sand3d และคอมไพล์ .glb บนเครื่อง (สูงสุด 3 รอบ)...",
            },
        )
        res = studio.run_closed_loop(
            item_id=args.job_id,
            family=args.prompt,
            image_path=img_path,
            out_glb_dir=out_dir / "glb",
            out_render_dir=out_dir / "renders",
            max_iters=args.max_iters,
            max_new_tokens=args.max_tokens,
        )
        peak_gib = studio.vlm.peak_memory_gib()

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
        "stage_en": "Finished local Closed-Loop 3D generation!" if res.best_build_ok else "Finished (no valid .glb built — inspect error trace & edit code).",
        "stage_th": "สร้างโมเดล 3D และตรวจด้วย Visual Critic เสร็จสมบูรณ์!" if res.best_build_ok else "เสร็จสิ้น (ยังคอมไพล์ไม่ผ่าน — ดูข้อความผิดพลาดหรือลองปรับโค้ดด้านล่าง)",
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
    p_gen.add_argument("--max-tokens", type=int, default=640)

    args = ap.parse_args()
    if args.cmd == "rag":
        cmd_rag_neural(args)
    else:
        cmd_generate(args)


if __name__ == "__main__":
    main()
