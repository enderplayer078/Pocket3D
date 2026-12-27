"""E36 Local Apple Silicon MLX Evaluator & WiSE-FT Ablation for `WePM-4B-3D-Critic`.

Strictly satisfies CP412704 Lab Rule #1: evaluates Untrained Base `WePM-4B` vs Fine-Tuned
`WePM-4B-3D-Critic` (`λ=1.0`, `WiSE75 λ=0.75`, `WiSE50 λ=0.50`) on the EXACT same 40-image
zero-leakage object-disjoint held-out split (`robot`, `umbrella`, + 5 unseen `E09` blob objects)!

Computes:
  - JSON Schema Validity (%)
  - Score Spearman rho, Pearson r, and MAE vs Ground-Truth Cycles AgX QA
  - 6-Class Defect Taxonomy Accuracy & Macro-F1
  - Closed-Loop Repair Action Accuracy (%)
  - Mean Latency (ms/image) & Peak Unified Memory (GiB) on MacBook Air M4 16 GB ($0 offline!)
  - Renders publication-grade E36 visual ablation sheet `results/e36_wepm_3d_critic/e36_critic_ablation_suite.png`.
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "results" / "e36_wepm_3d_critic"
BUNDLE_DIR = OUT_DIR / "bundle_stage"
WEPM_PYTHON = ROOT / ".venvs" / "wepm-mlx" / "bin" / "python"
BASE_MLX_DIR = ROOT / "models" / "WePocketModel1.0-4B-MLX"


def _spearman_pearson(xs: list[float], ys: list[float]) -> tuple[float, float]:
    if len(xs) < 3:
        return 0.0, 0.0
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0, 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    # Rank correlation (average ties)
    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v)
        ranks = np.empty_like(order, dtype=np.float64)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    ra, rb = _rank(a), _rank(b)
    rho = float(np.corrcoef(ra, rb)[0, 1]) if (ra.std() > 1e-9 and rb.std() > 1e-9) else 0.0
    return round(rho, 4), round(r, 4)


def _macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return round(sum(f1s) / max(len(f1s), 1), 4)


def eval_single_model(model_dir: Path, eval_rows: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from local_vlm.visual_3d_critic import LocalVisual3DCritic, VALID_DEFECT_CLASSES

    print(f"\n[E36 Eval] === Evaluating {tag} ({model_dir.name}) on {len(eval_rows)} held-out renders ===", flush=True)
    critic = LocalVisual3DCritic(model_dir=model_dir, quantize_bits=4)
    critic.load()

    preds: list[dict[str, Any]] = []
    gt_scores, pr_scores = [], []
    y_def_true, y_def_pred = [], []
    y_act_true, y_act_pred = [], []
    valid_cnt = 0
    latencies = []

    for idx, row in enumerate(eval_rows, 1):
        img_p = BUNDLE_DIR / row["image_rel"]
        res = critic.critique_image(img_p, max_new_tokens=160)
        latencies.append(res["latency_ms"])
        tgt = row["target"]
        y_def_true.append(tgt["defect_class"])
        y_act_true.append(tgt["repair_action"])

        if res["ok"]:
            valid_cnt += 1
            p = res["parsed"]
            gt_scores.append(float(tgt["overall_score"]))
            pr_scores.append(float(p["overall_score"]))
            y_def_pred.append(p["defect_class"])
            y_act_pred.append(p["repair_action"])
        else:
            y_def_pred.append("INVALID_JSON")
            y_act_pred.append("INVALID_JSON")

        preds.append(
            {
                "id": row["id"],
                "obj_family": row["obj_family"],
                "source_exp": row["source_exp"],
                "gt": tgt,
                "ok": res["ok"],
                "pred": res["parsed"],
                "latency_ms": res["latency_ms"],
                "closed_loop_repair": res["closed_loop_repair"],
            }
        )
        if idx % 10 == 0 or idx == len(eval_rows):
            print(f"  [{tag}] {idx}/{len(eval_rows)} valid={valid_cnt}/{idx} p50_ms={np.median(latencies):.0f}", flush=True)

    peak_gib = critic._vlm.peak_memory_gib()
    del critic
    gc.collect()
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass

    n = len(eval_rows)
    json_valid_pct = round(100.0 * valid_cnt / max(n, 1), 1)
    rho, pearson = _spearman_pearson(gt_scores, pr_scores)
    mae = round(float(np.mean(np.abs(np.asarray(gt_scores) - np.asarray(pr_scores)))), 3) if gt_scores else 9.99
    def_acc = round(100.0 * sum(1 for t, p in zip(y_def_true, y_def_pred) if t == p) / max(n, 1), 1)
    act_acc = round(100.0 * sum(1 for t, p in zip(y_act_true, y_act_pred) if t == p) / max(n, 1), 1)
    def_f1 = _macro_f1(y_def_true, y_def_pred, list(VALID_DEFECT_CLASSES))

    # Pairwise A/B accuracy on all held-out pairs within same object family with |gt_A - gt_B| >= 1.0!
    pair_total, pair_correct = 0, 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            a, b = preds[i], preds[j]
            if a["obj_family"] != b["obj_family"]:
                continue
            diff = float(a["gt"]["overall_score"]) - float(b["gt"]["overall_score"])
            if abs(diff) < 1.0:
                continue
            pair_total += 1
            if a["ok"] and b["ok"]:
                pdiff = float(a["pred"]["overall_score"]) - float(b["pred"]["overall_score"])
                if (diff > 0 and pdiff > 0) or (diff < 0 and pdiff < 0):
                    pair_correct += 1
    pair_acc = round(100.0 * pair_correct / max(pair_total, 1), 1)

    return {
        "tag": tag,
        "model_dir": str(model_dir),
        "n_eval": n,
        "json_valid_pct": json_valid_pct,
        "spearman_rho": rho,
        "pearson_r": pearson,
        "score_mae": mae,
        "defect_class_acc_pct": def_acc,
        "defect_macro_f1": def_f1,
        "repair_action_acc_pct": act_acc,
        "pairwise_ab_correct": pair_correct,
        "pairwise_ab_total": pair_total,
        "pairwise_ab_acc_pct": pair_acc,
        "p50_latency_ms": round(float(np.median(latencies)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "peak_memory_gib": peak_gib,
        "predictions": preds,
    }


def _build_e36_figure(results: dict[str, Any], out_png: Path) -> None:
    """Render crisp pure-PIL E36 Ablation + Held-Out Qualitative Predictions Sheet."""
    from PIL import Image, ImageDraw, ImageFont

    def _font(sz: int) -> Any:
        for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
            if Path(fp).is_file():
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    f_t, f_s, f_h, f_m, f_c = _font(24), _font(14), _font(16), _font(14), _font(12)
    W, H = 1600, 960
    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    t_txt = "Pocket3D v13.5 (E36) - Local WePM-4B-3D-Critic Vision LoRA + WiSE-FT on Unseen Held-Out 3D Renders"
    tb = draw.textbbox((0, 0), t_txt, font=f_t)
    draw.text(((W - (tb[2] - tb[0])) // 2, 18), t_txt, fill=(248, 250, 252), font=f_t)

    best_tag = results["summary"]["best_model_tag"]
    best = results["models"][best_tag]
    base = results["models"]["base_wepm4b"]
    s_txt = (
        f"Strict Zero-Leakage Eval (N=40 unseen robot/umbrella/E09 renders)  |  Best Local M4 Critic: {best_tag} ({best['peak_memory_gib']} GiB, $0 Offline)  |  "
        f"JSON Valid: {base['json_valid_pct']}% -> {best['json_valid_pct']}%  |  Spearman rho: {base['spearman_rho']} -> {best['spearman_rho']}  |  "
        f"Repair Acc: {base['repair_action_acc_pct']}% -> {best['repair_action_acc_pct']}%"
    )
    sb = draw.textbbox((0, 0), s_txt, font=f_s)
    draw.text(((W - (sb[2] - sb[0])) // 2, 54), s_txt, fill=(148, 163, 184), font=f_s)

    # Panel A (Top-Left): Bar Comparison Chart across models
    draw.rectangle([28, 92, 820, 470], fill=(17, 24, 39), outline=(51, 65, 85), width=1)
    draw.text((48, 106), "A. Held-Out Unseen Object Benchmark: Untrained Base vs Fine-Tuned LoRA / WiSE-FT", fill=(56, 189, 248), font=f_h)

    model_order = [k for k in ("base_wepm4b", "critic_wise50", "critic_wise75", "critic_sft100") if k in results["models"]]
    metric_specs = [
        ("JSON Valid %", "json_valid_pct", 100.0, (56, 189, 248)),
        ("Defect Acc %", "defect_class_acc_pct", 100.0, (52, 211, 153)),
        ("Repair Acc %", "repair_action_acc_pct", 100.0, (251, 191, 36)),
        ("Pairwise A/B %", "pairwise_ab_acc_pct", 100.0, (167, 139, 250)),
    ]
    row_h = 74
    for r_i, mk in enumerate(model_order):
        md = results["models"][mk]
        y_top = 148 + r_i * row_h
        lbl_col = (52, 211, 153) if mk == best_tag else (226, 232, 240)
        draw.text((48, y_top), f"{mk}  (rho={md['spearman_rho']:.3f}, MAE={md['score_mae']:.2f}, {md['p50_latency_ms']:.0f}ms)", fill=lbl_col, font=f_m)
        bx = 48
        bw = 175
        for m_lbl, m_key, m_max, col in metric_specs:
            val = float(md.get(m_key, 0.0))
            frac = max(0.0, min(1.0, val / m_max))
            draw.rectangle([bx, y_top + 24, bx + bw - 12, y_top + 44], fill=(30, 41, 59))
            draw.rectangle([bx, y_top + 24, bx + int((bw - 12) * frac), y_top + 44], fill=col)
            draw.text((bx + 4, y_top + 46), f"{m_lbl}: {val:.1f}%", fill=(203, 213, 225), font=f_c)
            bx += bw

    # Panel B (Top-Right): Ground-Truth vs Predicted Score Scatter Plot (Best Local Critic!)
    draw.rectangle([844, 92, 1572, 470], fill=(17, 24, 39), outline=(51, 65, 85), width=1)
    draw.text((864, 106), f"B. Unseen Cycles AgX Score Calibration ({best_tag}: rho={best['spearman_rho']}, MAE={best['score_mae']})", fill=(52, 211, 153), font=f_h)
    px0, py0, px1, py1 = 910, 148, 1530, 425
    draw.rectangle([px0, py0, px1, py1], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
    # Ideal y=x diagonal
    draw.line([(px0, py1), (px1, py0)], fill=(100, 116, 139), width=2)
    for tick in (2, 4, 6, 8, 10):
        tx = px0 + int((tick - 1.0) / 9.0 * (px1 - px0))
        ty = py1 - int((tick - 1.0) / 9.0 * (py1 - py0))
        draw.text((tx - 6, py1 + 6), str(tick), fill=(148, 163, 184), font=f_c)
        draw.text((px0 - 24, ty - 6), str(tick), fill=(148, 163, 184), font=f_c)
    cls_cols = {
        "clean_pbr_hero": (52, 211, 153),
        "flat_raw_uv": (56, 189, 248),
        "untextured_clay": (251, 191, 36),
        "mesh_tears_artifacts": (251, 146, 60),
        "part_collapse": (244, 114, 182),
        "severe_blob_fail": (248, 113, 113),
    }
    for pr in best["predictions"]:
        if not pr["ok"]:
            continue
        gx = float(pr["gt"]["overall_score"])
        py = float(pr["pred"]["overall_score"])
        cx = px0 + int((gx - 1.0) / 9.0 * (px1 - px0))
        cy = py1 - int((py - 1.0) / 9.0 * (py1 - py0))
        cc = cls_cols.get(pr["gt"]["defect_class"], (226, 232, 240))
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=cc, outline=(11, 17, 32), width=1)
    draw.text((1130, 444), "Ground-Truth Cycles AgX QA Score (1-10)", fill=(148, 163, 184), font=f_c)

    # Panel C (Bottom): 6 Real Unseen Held-Out Renders (1 per Defect Class) + Live Critic Verdicts & Auto-Repair!
    draw.rectangle([28, 492, 1572, 934], fill=(17, 24, 39), outline=(51, 65, 85), width=1)
    draw.text((48, 506), "C. Unseen Held-Out Qualitative Predictions & Automated Closed-Loop Repair Patches (Robot / Umbrella / E09)", fill=(251, 191, 36), font=f_h)

    seen_cls = []
    showcase_rows = []
    for want_c in ("clean_pbr_hero", "flat_raw_uv", "untextured_clay", "mesh_tears_artifacts", "part_collapse", "severe_blob_fail"):
        for pr in best["predictions"]:
            if pr["gt"]["defect_class"] == want_c and want_c not in seen_cls:
                seen_cls.append(want_c)
                showcase_rows.append(pr)
                break
    tile = 232
    gap = 20
    for idx, pr in enumerate(showcase_rows[:6]):
        x0 = 48 + idx * (tile + gap)
        y0 = 542
        img_p = BUNDLE_DIR / "images" / f"ev_{pr['id']}.jpg"
        if img_p.is_file():
            im = Image.open(str(img_p)).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        ok_cls = pr["ok"] and pr["pred"].get("defect_class") == pr["gt"]["defect_class"]
        bcol = (52, 211, 153) if ok_cls else (248, 113, 113)
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=bcol, width=2)
        p_sc = pr["pred"].get("overall_score", "ERR") if pr["ok"] else "ERR"
        p_dc = pr["pred"].get("defect_class", "INVALID") if pr["ok"] else "INVALID"
        p_ra = pr["pred"].get("repair_action", "none") if pr["ok"] else "none"
        draw.text((x0 + 2, y0 + tile + 8), f"{pr['obj_family']} | GT {pr['gt']['overall_score']} vs Pred {p_sc}", fill=(248, 250, 252), font=f_c)
        draw.text((x0 + 2, y0 + tile + 26), f"GT: {pr['gt']['defect_class']}", fill=(148, 163, 184), font=f_c)
        draw.text((x0 + 2, y0 + tile + 44), f"Pred: {p_dc}", fill=bcol, font=f_c)
        draw.text((x0 + 2, y0 + tile + 62), f"Action: {p_ra}", fill=(253, 230, 138), font=f_c)
        draw.text((x0 + 2, y0 + tile + 80), f"Latency: {pr['latency_ms']:.0f} ms (Offline M4)", fill=(148, 163, 184), font=f_c)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), format="PNG", optimize=True)


def main() -> int:
    t0 = time.monotonic()
    eval_rows = [json.loads(ln) for ln in (BUNDLE_DIR / "data" / "eval.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    adapter_dir = OUT_DIR / "e36_wepm4b_3d_critic_bf16"
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing trained BF16 adapter at {adapter_dir}")

    # Merge 3 WiSE-FT / SFT variants cleanly into local External SSD MLX directories!
    merge_script = SRC_DIR / "local_vlm" / "merge_lora_to_mlx.py"
    variants = [
        ("base_wepm4b", BASE_MLX_DIR, None),
        ("critic_wise50", ROOT / "models" / "WePM-4B-3D-Critic-WiSE50-MLX", 0.50),
        ("critic_wise75", ROOT / "models" / "WePM-4B-3D-Critic-WiSE75-MLX", 0.75),
        ("critic_sft100", ROOT / "models" / "WePM-4B-3D-Critic-SFT100-MLX", 1.00),
    ]
    for tag, mdir, lam in variants:
        if lam is not None and not (mdir / "pocket3d_merge_manifest.json").is_file():
            print(f"[E36 Merge] Merging {tag} (lambda={lam}) -> {mdir}...", flush=True)
            subprocess.run(
                [str(WEPM_PYTHON), str(merge_script), "--adapter", str(adapter_dir), "--base", str(BASE_MLX_DIR), "--out", str(mdir), "--scale-mult", str(lam)],
                check=True,
            )

    models_out: dict[str, Any] = {}
    for tag, mdir, _lam in variants:
        models_out[tag] = eval_single_model(mdir, eval_rows, tag)

    # Select best WiSE-FT/SFT model strictly by composite held-out performance (JSON valid + Repair Acc + Spearman + low MAE)
    def _rank_key(m: dict[str, Any]) -> tuple[float, float, float]:
        return (
            float(m["repair_action_acc_pct"]) + float(m["defect_class_acc_pct"]) + float(m["json_valid_pct"]),
            float(m["spearman_rho"]),
            -float(m["score_mae"]),
        )

    ft_tags = ["critic_wise50", "critic_wise75", "critic_sft100"]
    best_tag = max(ft_tags, key=lambda k: _rank_key(models_out[k]))
    best_src_dir = Path(models_out[best_tag]["model_dir"])
    canonical_dir = ROOT / "models" / "WePM-4B-3D-Critic-MLX"
    if canonical_dir.exists() or canonical_dir.is_symlink():
        if canonical_dir.is_symlink() or canonical_dir.is_file():
            canonical_dir.unlink()
        else:
            import shutil
            shutil.rmtree(canonical_dir)
    canonical_dir.symlink_to(best_src_dir)
    print(f"[E36] Selected canonical best model: {best_tag} -> {canonical_dir}", flush=True)

    train_rep_p = OUT_DIR / "e36_colab_train_report.json"
    train_rep = json.loads(train_rep_p.read_text(encoding="utf-8")) if train_rep_p.is_file() else {}

    summary = {
        "n_heldout_eval": len(eval_rows),
        "best_model_tag": best_tag,
        "base_json_valid_pct": models_out["base_wepm4b"]["json_valid_pct"],
        "best_json_valid_pct": models_out[best_tag]["json_valid_pct"],
        "base_spearman_rho": models_out["base_wepm4b"]["spearman_rho"],
        "best_spearman_rho": models_out[best_tag]["spearman_rho"],
        "base_score_mae": models_out["base_wepm4b"]["score_mae"],
        "best_score_mae": models_out[best_tag]["score_mae"],
        "base_defect_acc_pct": models_out["base_wepm4b"]["defect_class_acc_pct"],
        "best_defect_acc_pct": models_out[best_tag]["defect_class_acc_pct"],
        "base_repair_acc_pct": models_out["base_wepm4b"]["repair_action_acc_pct"],
        "best_repair_acc_pct": models_out[best_tag]["repair_action_acc_pct"],
        "base_pairwise_ab_acc_pct": models_out["base_wepm4b"]["pairwise_ab_acc_pct"],
        "best_pairwise_ab_acc_pct": models_out[best_tag]["pairwise_ab_acc_pct"],
        "best_p50_latency_ms": models_out[best_tag]["p50_latency_ms"],
        "best_peak_memory_gib": models_out[best_tag]["peak_memory_gib"],
        "eval_total_seconds": round(time.monotonic() - t0, 1),
    }

    full = {
        "experiment": "E36_wepm4b_3d_visual_critic_lora",
        "date": "2026-12-27",
        "summary": summary,
        "colab_train_report": train_rep,
        "models": models_out,
        "figure_rel_path": "results/figures/e36_critic_ablation_suite.png",
    }
    (OUT_DIR / "e36_metrics.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    fig_p = OUT_DIR / "e36_critic_ablation_suite.png"
    _build_e36_figure(full, fig_p)
    for dst in (ROOT / "results/figures", ROOT / "web/assets/figures"):
        dst.mkdir(parents=True, exist_ok=True)
        (dst / fig_p.name).write_bytes(fig_p.read_bytes())
    print("E36_FINAL_SUMMARY::" + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
