"""PocketVoxel v7 Stage 4 — Formal 20-Object Strictly Held-Out Open-Vocabulary Evaluation (`E08`).

Evaluates any local Apple Silicon MLX model (Untuned 7B, PocketVoxel-Coder-7B-v7-SFT,
PocketVoxel-Coder-7B-v7-GRPO) across 20 strictly unseen objects spanning 5 domains:
  - Living Creatures (4): Fox, Sea Turtle, Owl, Baby Elephant
  - Fantasy & Characters (4): Wizard Hat, Knight Helmet, King Slime, Snowman
  - Instruments & Vehicles (4): Biplane, Vespa Scooter, Grand Piano, Trumpet
  - Collectibles & Toys (4): Great Ball, Rubik's Cube, Duck Pull Toy, Toy Train
  - Food & Everyday Architecture (4): Ramen Bowl, Coffee Mug, Lighthouse, Potted Cactus

Logs deterministic BrickGPT connectivity (`1-component %`), floating ratio, perceptual color
diversity, Pass@1 vs Pass@3 closed-loop repair rate, peak unified RAM, and renders a 20-tile
128^3 Cycles PBR studio showcase contact sheet!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT))

from src.voxel_3d.pocketvoxel_generator import generate_pocketvoxel_local


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Local MLX model directory under /Volumes/A/AI Workshop II/models/")
    ap.add_argument("--run-name", required=True, help="Slug for output directory, e.g. untuned_7b or v7_grpo_7b")
    ap.add_argument("--lang", choices=["en", "th"], default="en")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--few-shot", action="store_true")
    args = ap.parse_args()

    eval_items = json.loads((ROOT / "data" / "pocketvoxel_v7" / "eval_20_open_vocab.json").read_text(encoding="utf-8"))[: args.limit]
    out_dir = ROOT / "results" / f"e08_open_vocab_{args.run_name}_{args.lang}"
    out_dir.mkdir(parents=True, exist_ok=True)

    from local_vlm.mlx_coder_client import MLXCoderClient

    rows: list[dict[str, Any]] = []
    t_all = time.monotonic()
    with MLXCoderClient(model_dir=args.model_dir) as shared_coder:
        print(f"[E08] Loaded {Path(args.model_dir).name} once in {shared_coder.load_seconds}s ({shared_coder.peak_memory_gib()} GiB)", flush=True)
        for idx, item in enumerate(eval_items, 1):
            prompt = item[args.lang]
            res = generate_pocketvoxel_local(
                prompt=prompt,
                out_dir=out_dir / item["id"],
                res=args.res,
                coder_model_dir=args.model_dir,
                coder_client=shared_coder,
                max_iters=args.max_iters,
                use_few_shot=args.few_shot,
            )
            aud = res.get("audit") or {}
            atts = res.get("attempts") or []
            pass_at_1 = bool(atts and atts[0].get("passed"))
            params_dict = res.get("params") or {}
            rec = {
                "id": item["id"],
                "slug": item["id"],
                "domain": item["domain"],
                "split": item.get("split", "unknown"),
                "lang": args.lang,
                "label": f"{item['id'][8:]} (c={aud.get('n_components', 0)}, R={aud.get('reward_total', 0):.2f})",
                "ok": bool(res.get("ok")),
                "glb": res.get("glb_path"),
                "pass_at_1": pass_at_1,
                "passed": bool(aud.get("passed")),
                "has_params": len(params_dict) > 0,
                "n_params": len(params_dict),
                "n_attempts": len(atts),
                "n_calls": aud.get("n_calls", 0),
                "n_components": aud.get("n_components", 0),
                "floating_ratio": aud.get("floating_ratio", 1.0),
                "n_distinct_colors": aud.get("n_distinct_colors", 0),
                "reward_total": aud.get("reward_total", 0.0),
                "elapsed_s": res.get("elapsed_seconds", 0.0),
                "peak_gib": res.get("peak_memory_gib", 0.0),
            }
            rows.append(rec)
            print(
                f"[{idx:2d}/{len(eval_items)}] {item['id']:22s} [{rec['split'][:9]}] | ok={rec['ok']} p@1={pass_at_1} pass={rec['passed']} "
                f"comp={rec['n_components']} col={rec['n_distinct_colors']} P={rec['n_params']} R={rec['reward_total']:.3f} ({rec['elapsed_s']}s)",
                flush=True,
            )

    def _agg_slice(slice_rows: list[dict[str, Any]]) -> dict[str, Any]:
        ns = max(1, len(slice_rows))
        return {
            "n": len(slice_rows),
            "compile_rate": round(sum(1 for r in slice_rows if r["ok"]) / ns, 4),
            "pass_at_1_rate": round(sum(1 for r in slice_rows if r["pass_at_1"]) / ns, 4),
            "pass_at_k_rate": round(sum(1 for r in slice_rows if r["passed"]) / ns, 4),
            "single_comp_rate": round(sum(1 for r in slice_rows if r["n_components"] == 1) / ns, 4),
            "has_params_rate": round(sum(1 for r in slice_rows if r["has_params"]) / ns, 4),
            "mean_reward": round(sum(r["reward_total"] for r in slice_rows) / ns, 4),
            "mean_colors": round(sum(r["n_distinct_colors"] for r in slice_rows) / ns, 2),
        }

    n = max(1, len(rows))
    zero_shot_rows = [r for r in rows if r["split"] == "zero_shot_unseen_class"]
    seen_cls_rows = [r for r in rows if r["split"] == "novel_instance_seen_class"]
    agg = {
        "run_name": args.run_name,
        "model": Path(args.model_dir).name,
        "lang": args.lang,
        "res": args.res,
        "n_eval": len(rows),
        "compile_rate": round(sum(1 for r in rows if r["ok"]) / n, 4),
        "pass_at_1_rate": round(sum(1 for r in rows if r["pass_at_1"]) / n, 4),
        "pass_at_k_rate": round(sum(1 for r in rows if r["passed"]) / n, 4),
        "single_comp_rate": round(sum(1 for r in rows if r["n_components"] == 1) / n, 4),
        "has_params_rate": round(sum(1 for r in rows if r["has_params"]) / n, 4),
        "mean_reward": round(sum(r["reward_total"] for r in rows) / n, 4),
        "mean_colors": round(sum(r["n_distinct_colors"] for r in rows) / n, 2),
        "mean_seconds": round(sum(r["elapsed_s"] for r in rows) / n, 2),
        "peak_memory_gib": round(max((r["peak_gib"] for r in rows), default=0.0), 3),
        "total_wall_seconds": round(time.monotonic() - t_all, 1),
        "by_split": {
            "zero_shot_unseen_class": _agg_slice(zero_shot_rows) if zero_shot_rows else {},
            "novel_instance_seen_class": _agg_slice(seen_cls_rows) if seen_cls_rows else {},
        },
        "items": rows,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "render_manifest.json").write_text(
        json.dumps([{"slug": r["slug"], "label": r["label"], "glb": r["glb"]} for r in rows if r.get("glb")], indent=2),
        encoding="utf-8",
    )
    print("\n=== E08 AGGREGATE SUMMARY ===")
    print(json.dumps({k: v for k, v in agg.items() if k != "items"}, indent=2))

    # Render Cycles PBR 20-tile contact sheet automatically
    bpy_py = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"
    grid_png = out_dir / f"e08_{args.run_name}_{args.lang}_grid.png"
    subprocess.run(
        [str(bpy_py), str(ROOT / "src" / "voxel_3d" / "render_studio.py"), str(out_dir / "render_manifest.json"), str(grid_png), "5"],
        check=True,
    )
    print("Rendered contact sheet ->", grid_png)


if __name__ == "__main__":
    main()
