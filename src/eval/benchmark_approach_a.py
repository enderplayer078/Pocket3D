"""Phase 7 / Approach A Scientific Benchmark:
  1. From-Scratch vs Retrieve-then-Edit (on RAG-Rich 4,400+ library)
  2. Model Shootout on identical 8 Thai + English parametric prompts:
       - WePM-4B-MLX-Pocket3D-SFT (From-Scratch baseline)
       - WePM-4B-MLX-Pocket3D-SFT (Retrieve-then-Edit)
       - Qwen2.5-Coder-7B-Instruct-4bit (Retrieve-then-Edit)
       - Qwen3-8B-4bit (Retrieve-then-Edit)
  Evaluates: Pass@1, CL(k<=3) Build Rate, Exact Millimeter Dimension Adherence, Color/Material
  Instruction Adherence, Mesh Count, Auto-Extracted Parametric Sliders, WePM-4B 4-View Critic
  (Mode E Visual Sim + Mode J P(acc)), Latency, and Peak Metal RAM.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / "cache" / "pip"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "local_vlm"))

from local_vlm.mlx_coder_client import MLXCoderClient  # noqa: E402
from local_vlm.wepm_client import PocketVLM  # noqa: E402
from rag_3d.retriever import AssetRAGRetriever  # noqa: E402
from studio.parametric import extract_parameters  # noqa: E402
from studio.retrieve_edit import run_retrieve_then_edit  # noqa: E402
from studio.visual_critic import evaluate_visual_fidelity  # noqa: E402

OUT_ROOT = ROOT / "results" / "phase7_approach_a"
MODELS_DIR = ROOT / "models"
WEPM_4B_SFT = MODELS_DIR / "WePM-4B-MLX-Pocket3D-SFT"
QWEN25_CODER_7B = MODELS_DIR / "Qwen2.5-Coder-7B-Instruct-4bit"
QWEN3_8B = MODELS_DIR / "Qwen3-8B-4bit"

HEX_RE = re.compile(r"#([0-9a-fA-F]{6})")


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _check_color_rule(code: str, rule: str) -> bool:
    hexes = [_hex_to_rgb(m) for m in HEX_RE.findall(code)]
    low = code.lower()
    if rule == "dark_metal":
        has_metal = any(k in low for k in ("painted_metal", "steel", "brushed_steel", "iron", "aluminium"))
        has_dark = any(max(r, g, b) <= 75 for r, g, b in hexes)
        return has_metal or has_dark
    if rule == "green":
        return any(g > r + 15 and g > b + 10 for r, g, b in hexes)
    if rule == "light_wood_and_dark_gray":
        has_light = any(r >= 175 and g >= 145 for r, g, b in hexes) or "birch" in low
        has_dark = any(max(r, g, b) <= 95 for r, g, b in hexes)
        return has_light and has_dark
    if rule == "white_marble_brass":
        has_marble = "marble" in low or any(min(r, g, b) >= 210 for r, g, b in hexes)
        has_brass = "brass" in low or any(r > 165 and g > 125 and b < 110 for r, g, b in hexes)
        return has_marble and has_brass
    if rule == "dark_walnut":
        return "walnut" in low and any(r <= 125 and r > b for r, g, b in hexes)
    if rule == "red_and_black":
        has_red = any(r > g + 35 and r > b + 35 for r, g, b in hexes)
        has_dark = any(max(r, g, b) <= 75 for r, g, b in hexes)
        return has_red and has_dark
    if rule == "navy_blue":
        return any(b > r + 25 and b >= g for r, g, b in hexes)
    if rule == "chrome_and_cream":
        has_chrome = any(k in low for k in ("chrome", "steel", "brushed_steel"))
        has_cream = any(r >= 210 and g >= 195 and b >= 160 for r, g, b in hexes)
        return has_chrome and has_cream
    return True


def _check_dimensions(extents_mm: list[float], target_sorted_mm: list[float], tol: float = 0.14) -> tuple[bool, float]:
    """Compare sorted GLB extents (axis-order invariant across Y-up / Z-up glTF) against target."""
    if not extents_mm or len(extents_mm) != 3:
        return False, 1.0
    a = sorted(extents_mm)
    b = sorted(target_sorted_mm)
    rel_errs = [abs(x - y) / max(y, 1.0) for x, y in zip(a, b)]
    max_err = round(max(rel_errs), 4)
    return (max_err <= tol), max_err


BENCHMARK_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "th_dining_table",
        "lang": "th",
        "prompt": "โต๊ะไม้ทานอาหารสี่เหลี่ยม กว้าง 150 ซม. ลึก 85 ซม. สูง 76 ซม. ท็อปสีไม้วอลนัทเข้ม ขาเหล็กสีดำ",
        "en_eval": "rectangular wooden dining table 150cm wide 85cm deep 76cm high with dark walnut tabletop and black metal legs",
        "target_extents_mm": [760.0, 850.0, 1500.0],
        "min_meshes": 5,
        "color_rule": "dark_metal",
    },
    {
        "id": "th_wooden_chair",
        "lang": "th",
        "prompt": "เก้าอี้ไม้มีพนักพิง กว้าง 48 ซม. ลึก 46 ซม. เบาะสูง 46 ซม. พนักพิงสูงเพิ่ม 50 ซม. เบาะผ้าสีเขียวเข้ม โครงไม้โอ๊ค",
        "en_eval": "wooden dining chair 48cm wide with dark green fabric seat cushion and oak frame",
        "target_extents_mm": [460.0, 480.0, 960.0],
        "min_meshes": 6,
        "color_rule": "green",
    },
    {
        "id": "th_office_desk",
        "lang": "th",
        "prompt": "โต๊ะทำงานโมเดิร์น กว้าง 160 ซม. ลึก 75 ซม. สูง 75 ซม. ท็อปสีไม้เบิร์ชสว่าง โครงขาเหล็กและตู้ลิ้นชักสีเทาเข้ม",
        "en_eval": "modern office desk 160cm wide 75cm deep 75cm high with light birch desktop and dark gray steel frame and drawers",
        "target_extents_mm": [750.0, 750.0, 1600.0],
        "min_meshes": 6,
        "color_rule": "light_wood_and_dark_gray",
    },
    {
        "id": "th_round_table",
        "lang": "th",
        "prompt": "โต๊ะกลางทรงกลม เส้นผ่านศูนย์กลาง 90 ซม. สูง 48 ซม. ท็อปหินอ่อนสีขาว ขาทองเหลือง",
        "en_eval": "round coffee table 90cm diameter 48cm high with white marble top and brass legs",
        "target_extents_mm": [480.0, 900.0, 900.0],
        "min_meshes": 5,
        "color_rule": "white_marble_brass",
    },
    {
        "id": "th_bookshelf",
        "lang": "th",
        "prompt": "ชั้นวางหนังสือ 4 ชั้น กว้าง 100 ซม. ลึก 35 ซม. สูง 180 ซม. ไม้สีวอลนัทเข้ม",
        "en_eval": "4-tier wooden bookshelf rack 100cm wide 35cm deep 180cm high in dark walnut",
        "target_extents_mm": [350.0, 1000.0, 1800.0],
        "min_meshes": 7,
        "color_rule": "dark_walnut",
    },
    {
        "id": "th_bar_stool",
        "lang": "th",
        "prompt": "เก้าอี้สตูลบาร์ สูง 75 ซม. เส้นผ่านศูนย์กลางเบาะ 38 ซม. เบาะสีแดงเข้ม ขาเหล็กดำ ห่วงพักเท้าทองเหลือง",
        "en_eval": "tall bar stool 75cm high 38cm seat diameter with dark red seat, black steel legs, and brass footrest ring",
        "target_extents_mm": [380.0, 380.0, 750.0],
        "min_meshes": 5,
        "color_rule": "red_and_black",
    },
    {
        "id": "en_coffee_mug",
        "lang": "en",
        "prompt": "Tall ceramic coffee mug 95 mm cup diameter and 120 mm cup height in matte navy blue with matching handle and white saucer",
        "en_eval": "tall navy blue ceramic coffee mug with handle on white saucer",
        "target_extents_mm": [132.0, 142.0, 158.0],
        "min_meshes": 3,
        "color_rule": "navy_blue",
    },
    {
        "id": "en_floor_lamp",
        "lang": "en",
        "prompt": "Minimalist studio floor lamp 175 cm total height with dark marble base, chrome pole, and warm cream cone shade 42 cm wide",
        "en_eval": "tall minimalist studio floor lamp with dark marble base, chrome pole, and warm cream cone shade",
        "target_extents_mm": [420.0, 420.0, 1750.0],
        "min_meshes": 4,
        "color_rule": "chrome_and_cream",
    },
]


def evaluate_config(
    *,
    config_id: str,
    model_path: Path,
    model_kind: str,  # "wepm" | "mlx_lm"
    mode: str,  # "retrieve_edit" | "from_scratch"
    retriever: AssetRAGRetriever,
    max_iters: int = 3,
    max_tokens: int = 1152,
) -> dict[str, Any]:
    print(f"\n============================================================", flush=True)
    print(f"Running Approach A Config: {config_id} ({model_path.name} | mode={mode})", flush=True)
    print(f"============================================================", flush=True)
    cfg_dir = OUT_ROOT / config_id
    cfg_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    if model_kind == "wepm":
        ctx = PocketVLM(model_dir=model_path, quantize_bits=4)
    else:
        ctx = MLXCoderClient(model_dir=model_path, enable_thinking=False)

    items_out: list[dict[str, Any]] = []
    with ctx as llm:
        load_s = llm.load_seconds
        print(f"  Loaded {model_path.name} in {load_s}s", flush=True)
        for idx, spec in enumerate(BENCHMARK_PROMPTS, 1):
            res = run_retrieve_then_edit(
                llm=llm,
                model_name=model_path.name,
                retriever=retriever,
                item_id=spec["id"],
                prompt=spec["prompt"],
                out_dir=cfg_dir,
                mode=mode,
                max_iters=max_iters,
                max_new_tokens=max_tokens,
                vlm_for_rag=None,  # identical retrieved base recipe across all models (controlled ablation)
            )
            dim_ok, dim_err = _check_dimensions(res.best_extents_mm, spec["target_extents_mm"], tol=0.16)
            color_ok = _check_color_rule(res.best_code, spec["color_rule"]) if res.best_build_ok else False
            multipart_ok = res.best_build_ok and (res.best_mesh_count >= spec["min_meshes"])
            n_params = len(extract_parameters(res.best_code)) if res.best_build_ok else 0

            rec = res.to_dict()
            rec["en_eval"] = spec["en_eval"]
            rec["lang"] = spec["lang"]
            rec["dim_ok"] = dim_ok
            rec["dim_max_rel_err"] = dim_err
            rec["color_ok"] = color_ok
            rec["multipart_ok"] = multipart_ok
            rec["params_count"] = n_params
            items_out.append(rec)

            tag = "PASS" if res.best_build_ok else "FAIL"
            print(
                f"  [{idx}/{len(BENCHMARK_PROMPTS)}] {spec['id']:16s} | {tag:4s} (try#{res.best_attempt_idx}) | "
                f"meshes={res.best_mesh_count:2d} | dim={int(dim_ok)}(err={dim_err:.2f}) | "
                f"col={int(color_ok)} | params={n_params:2d} | {res.total_seconds:5.1f}s | base={res.base_recipe_id}",
                flush=True,
            )
        peak_gib = llm.peak_memory_gib()

    return {
        "config_id": config_id,
        "model": model_path.name,
        "model_kind": model_kind,
        "mode": mode,
        "load_seconds": load_s,
        "peak_memory_gib": peak_gib,
        "total_wall_seconds": round(time.monotonic() - t_all, 2),
        "items": items_out,
    }


def score_all_renders_with_wepm4b(runs: list[dict[str, Any]]) -> None:
    """Unified blind Visual Critic evaluation: score every model's 4-view renders with WePM-4B Mode E + J."""
    print("\n============================================================", flush=True)
    print("Scoring ALL 4-view renders with WePM-4B-SFT Visual Critic (Mode E + Mode J)...", flush=True)
    print("============================================================", flush=True)
    with PocketVLM(model_dir=WEPM_4B_SFT, quantize_bits=4) as vlm:
        for run in runs:
            for item in run["items"]:
                rpath = item.get("best_render_path")
                if item.get("best_build_ok") and rpath and Path(rpath).is_file():
                    verdict = evaluate_visual_fidelity(
                        vlm,
                        render_4view_path=rpath,
                        target_description=item["en_eval"],
                        geom_reward=float(item["best_reward"]),
                        mesh_count=int(item["best_mesh_count"]),
                    )
                    item["critic"] = verdict.to_dict()
                else:
                    item["critic"] = None


def summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    items = run["items"]
    n = max(len(items), 1)
    p1 = sum(1 for x in items if x["pass1_build_ok"])
    cl = sum(1 for x in items if x["best_build_ok"])
    dim_ok = sum(1 for x in items if x["best_build_ok"] and x["dim_ok"])
    col_ok = sum(1 for x in items if x["best_build_ok"] and x["color_ok"])
    mp_ok = sum(1 for x in items if x["multipart_ok"])
    built = [x for x in items if x["best_build_ok"]]
    vis_scores = [x["critic"]["visual_sim_256d"] for x in built if x.get("critic")]
    jev_scores = [x["critic"]["p_accurate_multipart"] for x in built if x.get("critic")]
    comp_scores = [x["critic"]["composite_score"] for x in built if x.get("critic")]

    # Holistic quality score combining build, instruction adherence (dims+color), and 4-view critic
    pass_rate = cl / n
    dim_rate = dim_ok / n
    col_rate = col_ok / n
    mean_comp_all = sum((x["critic"]["composite_score"] if (x["best_build_ok"] and x.get("critic")) else 0.0) for x in items) / n
    overall_score = round(0.30 * pass_rate + 0.25 * dim_rate + 0.20 * col_rate + 0.25 * mean_comp_all, 4)

    summary = {
        "n_prompts": n,
        "pass1_rate": round(p1 / n, 4),
        "cl_pass_rate": round(cl / n, 4),
        "dim_adherence_rate": round(dim_rate, 4),
        "color_adherence_rate": round(col_rate, 4),
        "multipart_rate": round(mp_ok / n, 4),
        "mean_meshes_built": round(sum(x["best_mesh_count"] for x in built) / max(len(built), 1), 2),
        "mean_params_built": round(sum(x["params_count"] for x in built) / max(len(built), 1), 2),
        "mean_visual_sim_built": round(sum(vis_scores) / max(len(vis_scores), 1), 4) if vis_scores else 0.0,
        "mean_jev_acc_built": round(sum(jev_scores) / max(len(jev_scores), 1), 4) if jev_scores else 0.0,
        "mean_composite_built": round(sum(comp_scores) / max(len(comp_scores), 1), 4) if comp_scores else 0.0,
        "mean_composite_all": round(mean_comp_all, 4),
        "mean_latency_s": round(sum(x["total_seconds"] for x in items) / n, 2),
        "peak_memory_gib": run["peak_memory_gib"],
        "overall_score": overall_score,
    }
    run["summary"] = summary
    return summary


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    retriever = AssetRAGRetriever(npz_name="rag_rich")
    print(f"Loaded RAG index: {retriever.index_name} ({len(retriever.meta)} assets)", flush=True)

    configs = [
        ("wepm4b_from_scratch", WEPM_4B_SFT, "wepm", "from_scratch"),
        ("wepm4b_retrieve_edit", WEPM_4B_SFT, "wepm", "retrieve_edit"),
        ("qwen25_coder_7b_retrieve_edit", QWEN25_CODER_7B, "mlx_lm", "retrieve_edit"),
        ("qwen3_8b_retrieve_edit", QWEN3_8B, "mlx_lm", "retrieve_edit"),
    ]

    runs: list[dict[str, Any]] = []
    for cid, mpath, mkind, mode in configs:
        if not mpath.is_dir():
            print(f"[SKIP] Missing model dir: {mpath}", flush=True)
            continue
        run = evaluate_config(
            config_id=cid,
            model_path=mpath,
            model_kind=mkind,
            mode=mode,
            retriever=retriever,
            max_iters=3,
            max_tokens=1152,
        )
        runs.append(run)

    score_all_renders_with_wepm4b(runs)

    leaderboard = []
    for run in runs:
        s = summarize_run(run)
        leaderboard.append({"config_id": run["config_id"], "model": run["model"], "mode": run["mode"], **s})
    leaderboard.sort(key=lambda r: r["overall_score"], reverse=True)

    payload = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "MacBook Air M4 16GB (100% Local Apple Silicon 4-bit MLX)",
        "rag_index": retriever.index_name,
        "rag_size": len(retriever.meta),
        "n_prompts": len(BENCHMARK_PROMPTS),
        "winner_config": leaderboard[0]["config_id"] if leaderboard else None,
        "winner_model": leaderboard[0]["model"] if leaderboard else None,
        "leaderboard": leaderboard,
        "runs": runs,
    }
    out_json = ROOT / "results" / "phase7_approach_a_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ APPROACH A LEADERBOARD ================")
    for row in leaderboard:
        print(
            f"  {row['config_id']:32s} | Pass@1={row['pass1_rate']*100:5.1f}% | CL={row['cl_pass_rate']*100:5.1f}% | "
            f"Dim={row['dim_adherence_rate']*100:5.1f}% | Col={row['color_adherence_rate']*100:5.1f}% | "
            f"Vis={row['mean_visual_sim_built']:.3f} | JEV={row['mean_jev_acc_built']:.3f} | "
            f"Lat={row['mean_latency_s']:5.1f}s | RAM={row['peak_memory_gib']:.2f}GiB | Score={row['overall_score']:.4f}"
        )
    print(f"Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
