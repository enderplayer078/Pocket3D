"""Unified local MLX evaluator for E11-Bench-50 (Thai3D-Hard-25 + Recolor-25, ZERO Glossary).

Supports:
  - `--backend wepm`   : WePocketModel1.0-4B-MLX (base or merged/adapted MLX checkpoint)
  - `--backend mlx_lm` : Qwen2.5-Coder-7B-Instruct-4bit, Qwen3-8B-4bit, etc.
  - `--score-only <json>` : Re-scores saved raw predictions with frozen SigLIP on M4 MPS (`.venvs/mesh3d`)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.e11_architect.verifier import score_task_a, score_task_b  # noqa: E402

BENCH_PATH = ROOT / "data" / "e11_wepm4b_architect" / "e11_bench_50.json"
MESH_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"


def _run_wepm(model_dir: Path, bench: dict[str, Any], quantize_bits: int | None) -> dict[str, Any]:
    from local_vlm.wepm_client import PocketVLM

    preds_a: list[dict[str, Any]] = []
    preds_b: list[dict[str, Any]] = []
    t_total = time.monotonic()
    with PocketVLM(model_dir=model_dir, quantize_bits=quantize_bits) as vlm:
        load_s = vlm.load_seconds
        for i, item in enumerate(bench["thai3d_hard_25"], 1):
            t0 = time.monotonic()
            gen = vlm.generate(item["prompt_full"], max_new_tokens=180, temperature=0.0)
            dt = round(time.monotonic() - t0, 3)
            raw = (gen.get("text") or "").strip()
            preds_a.append({"id": item["id"], "group": item["group"], "prompt": item["prompt"], "raw": raw, "seconds": dt})
            if i % 5 == 0 or i == 25:
                print(f"  [Task A {i}/25] {item['id']} ({dt:.2f}s) -> {raw[:90]}", flush=True)

        for i, item in enumerate(bench["recolor_25"], 1):
            t0 = time.monotonic()
            gen = vlm.generate(item["prompt_full"], max_new_tokens=320, temperature=0.0)
            dt = round(time.monotonic() - t0, 3)
            raw = (gen.get("text") or "").strip()
            preds_b.append({"id": item["id"], "group": item["group"], "instruction": item["instruction"], "raw": raw, "seconds": dt})
            if i % 5 == 0 or i == 25:
                print(f"  [Task B {i}/25] {item['id']} ({dt:.2f}s) -> {raw[:90]}", flush=True)

        peak_gib = vlm.peak_memory_gib()
    return {
        "load_seconds": load_s,
        "total_seconds": round(time.monotonic() - t_total, 2),
        "peak_memory_gib": peak_gib,
        "preds_a": preds_a,
        "preds_b": preds_b,
    }


def _run_mlx_lm(model_dir: Path, bench: dict[str, Any], adapter_path: Path | None = None) -> dict[str, Any]:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    t0_load = time.monotonic()
    load_kwargs: dict[str, Any] = {}
    if adapter_path is not None:
        load_kwargs["adapter_path"] = str(adapter_path)
    model, tokenizer = mlx_lm.load(str(model_dir), **load_kwargs)
    load_s = round(time.monotonic() - t0_load, 3)
    sampler = make_sampler(temp=0.0)

    def _gen(prompt_txt: str, max_toks: int) -> tuple[str, float]:
        msgs = [{"role": "user", "content": prompt_txt}]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                formatted = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            formatted = prompt_txt
        t0 = time.monotonic()
        raw = mlx_lm.generate(model, tokenizer, prompt=formatted, max_tokens=max_toks, sampler=sampler, verbose=False)
        return (raw or "").strip(), round(time.monotonic() - t0, 3)

    preds_a: list[dict[str, Any]] = []
    preds_b: list[dict[str, Any]] = []
    t_total = time.monotonic()
    for i, item in enumerate(bench["thai3d_hard_25"], 1):
        raw, dt = _gen(item["prompt_full"], 180)
        preds_a.append({"id": item["id"], "group": item["group"], "prompt": item["prompt"], "raw": raw, "seconds": dt})
        if i % 5 == 0 or i == 25:
            print(f"  [Task A {i}/25] {item['id']} ({dt:.2f}s) -> {raw[:90]}", flush=True)

    for i, item in enumerate(bench["recolor_25"], 1):
        raw, dt = _gen(item["prompt_full"], 320)
        preds_b.append({"id": item["id"], "group": item["group"], "instruction": item["instruction"], "raw": raw, "seconds": dt})
        if i % 5 == 0 or i == 25:
            print(f"  [Task B {i}/25] {item['id']} ({dt:.2f}s) -> {raw[:90]}", flush=True)

    peak_gib = round(mx.get_peak_memory() / (2**30), 3)
    return {
        "load_seconds": load_s,
        "total_seconds": round(time.monotonic() - t_total, 2),
        "peak_memory_gib": peak_gib,
        "preds_a": preds_a,
        "preds_b": preds_b,
    }


def score_result_payload(payload: dict[str, Any], bench: dict[str, Any], use_siglip: bool) -> dict[str, Any]:
    siglip_fn = None
    if use_siglip:
        from src.e11_architect.siglip_scorer import SigLIPTextScorer

        scorer = SigLIPTextScorer()
        siglip_fn = scorer.similarity

    gt_a_map = {it["id"]: it for it in bench["thai3d_hard_25"]}
    gt_b_map = {it["id"]: it for it in bench["recolor_25"]}

    scored_a = []
    for p in payload["preds_a"]:
        sc = score_task_a(p["raw"], gt_a_map[p["id"]], siglip_sim_fn=siglip_fn)
        scored_a.append({**p, "score": sc})

    scored_b = []
    for p in payload["preds_b"]:
        sc = score_task_b(p["raw"], gt_b_map[p["id"]])
        scored_b.append({**p, "score": sc})

    n_a = len(scored_a)
    n_b = len(scored_b)

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / max(len(vals), 1), 4)

    # Group breakdown for Task A
    groups_a: dict[str, dict[str, Any]] = {}
    for gname in ("homonym_trap", "thai_cultural", "appliance_foliage", "rig_character_creature", "cad_furniture"):
        sub = [x for x in scored_a if x["group"] == gname]
        groups_a[gname] = {
            "n": len(sub),
            "r_arch": _mean([x["score"]["reward"] for x in sub]),
            "route_pose_acc": _mean([1.0 if x["score"]["route_pose_exact"] else 0.0 for x in sub]),
            "homonym_noun_acc": _mean([1.0 if x["score"]["homonym_noun_ok"] else 0.0 for x in sub]),
            "trap_hits": sum(1 for x in sub if x["score"]["trap_hit"]),
        }

    # Group breakdown for Task B
    groups_b: dict[str, dict[str, Any]] = {}
    for gname in ("single_th", "single_en", "multi_th", "multi_en", "neg_th", "neg_en"):
        sub = [x for x in scored_b if x["group"] == gname]
        if sub:
            groups_b[gname] = {
                "n": len(sub),
                "r_recolor": _mean([x["score"]["reward"] for x in sub]),
                "cluster_f1": _mean([x["score"]["r_cluster_f1"] for x in sub]),
                "untouched_leakage": _mean([x["score"]["untouched_leakage_rate"] for x in sub]),
            }

    valid_des = [x["score"]["mean_target_delta_e"] for x in scored_b if x["score"]["mean_target_delta_e"] is not None]
    summary = {
        "model_label": payload["model_label"],
        "siglip_verified": bool(use_siglip),
        "peak_memory_gib": payload["peak_memory_gib"],
        "total_seconds": payload["total_seconds"],
        "task_a": {
            "n": n_a,
            "mean_r_arch": _mean([x["score"]["reward"] for x in scored_a]),
            "json_valid_rate": _mean([1.0 if x["score"]["json_valid"] else 0.0 for x in scored_a]),
            "route_acc": _mean([1.0 if x["score"]["route_ok"] else 0.0 for x in scored_a]),
            "asset_type_acc": _mean([1.0 if x["score"]["asset_type_ok"] else 0.0 for x in scored_a]),
            "rest_pose_acc": _mean([1.0 if x["score"]["rest_pose_ok"] else 0.0 for x in scored_a]),
            "route_pose_exact_acc": _mean([1.0 if x["score"]["route_pose_exact"] else 0.0 for x in scored_a]),
            "homonym_noun_acc": _mean([1.0 if x["score"]["homonym_noun_ok"] else 0.0 for x in scored_a]),
            "trap_hits": sum(1 for x in scored_a if x["score"]["trap_hit"]),
            "mean_r_semantic": _mean([x["score"]["r_semantic"] for x in scored_a]),
            "mean_r_sculptability": _mean([x["score"]["r_sculptability"] for x in scored_a]),
            "avg_seconds": _mean([x["seconds"] for x in scored_a]),
            "by_group": groups_a,
        },
        "task_b": {
            "n": n_b,
            "mean_r_recolor": _mean([x["score"]["reward"] for x in scored_b]),
            "json_valid_rate": _mean([1.0 if x["score"]["json_valid"] else 0.0 for x in scored_b]),
            "exact_cluster_match_rate": _mean([1.0 if x["score"]["exact_cluster_match"] else 0.0 for x in scored_b]),
            "mean_cluster_f1": _mean([x["score"]["r_cluster_f1"] for x in scored_b]),
            "mean_untouched_leakage": _mean([x["score"]["untouched_leakage_rate"] for x in scored_b]),
            "mean_r_color_lab": _mean([x["score"]["r_color_lab"] for x in scored_b]),
            "mean_r_shading_mono": _mean([x["score"]["r_shading_mono"] for x in scored_b]),
            "mean_target_delta_e": round(sum(valid_des) / len(valid_des), 2) if valid_des else None,
            "avg_seconds": _mean([x["seconds"] for x in scored_b]),
            "by_group": groups_b,
        },
    }
    payload["scored_a"] = scored_a
    payload["scored_b"] = scored_b
    payload["summary"] = summary
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["wepm", "mlx_lm"], default="wepm")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--adapter-path", type=Path, default=None)
    ap.add_argument("--quantize-bits", type=int, default=4)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--score-only", action="store_true", help="Score existing --out-json with frozen SigLIP")
    ap.add_argument("--skip-siglip-subproc", action="store_true")
    args = ap.parse_args()

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    if args.score_only:
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        payload = score_result_payload(payload, bench, use_siglip=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
        return

    assert args.model_dir is not None, "--model-dir is required unless --score-only"
    label = args.label or args.model_dir.name
    print(f"=== E11-Bench-50 Zero-Glossary Eval: {label} ({args.backend}) ===", flush=True)
    qbits = None if args.quantize_bits <= 0 else args.quantize_bits
    if args.backend == "wepm":
        run_out = _run_wepm(args.model_dir, bench, quantize_bits=qbits)
    else:
        run_out = _run_mlx_lm(args.model_dir, bench, adapter_path=args.adapter_path)

    payload = {
        "model_label": label,
        "backend": args.backend,
        "model_dir": str(args.model_dir),
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "zero_glossary": True,
        **run_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Automatically invoke frozen SigLIP scoring in .venvs/mesh3d (MPS)
    if not args.skip_siglip_subproc and MESH_PYTHON.is_file():
        env = dict(os.environ)
        env["HF_HOME"] = str(ROOT / "cache" / "hf")
        env["HF_HUB_OFFLINE"] = "1"
        subprocess.run(
            [str(MESH_PYTHON), "-u", str(Path(__file__).resolve()), "--score-only", "--out-json", str(args.out_json)],
            check=True,
            env=env,
        )
    else:
        payload = score_result_payload(payload, bench, use_siglip=False)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
