"""Batched SigLIP Visual Audit of PocketVoxel v7 Dataset (`data/pocketvoxel_v7/`).

Scores every unique non-iconic script in `train.jsonl` + `val.jsonl` using our 4-view
pure-NumPy renderer + frozen `google/siglip-base-patch16-224` on Apple Silicon M4 MPS,
saving per-item visual alignment scores to `data/pocketvoxel_v8/v7_siglip_audit.jsonl`
so PocketVoxel v8 SFT trains ONLY on visually recognizable 3D assemblies!
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/Volumes/A/AI Workshop II/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path("/Volumes/A/AI Workshop II")
sys.path.insert(0, str(ROOT))

from src.voxel_3d.fast_render import CANONICAL_VIEWS, render_voxel_views
from src.voxel_3d.pocket_voxel import execute_pocketvoxel_code, strip_code_fences
from src.voxel_3d.visual_reward import (
    SigLIPVisualJudge,
    VIEW_WEIGHTS,
    _clean_prompt_for_siglip,
    _select_active_negatives,
)


def _extract_english_target(rec: dict[str, Any]) -> str:
    """Ensure Thai Toys4K prompts are judged in English using their category name."""
    prompt = rec["messages"][1]["content"]
    cat = str(rec.get("category") or "").replace("_", " ").strip()
    if rec.get("lang") == "th" and cat:
        return f"a stylized colorful 3D voxel toy model of a {cat}"
    return prompt


def main() -> None:
    t0 = time.monotonic()
    v7_dir = ROOT / "data" / "pocketvoxel_v7"
    v8_dir = ROOT / "data" / "pocketvoxel_v8"
    v8_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for fn in ("train.jsonl", "val.jsonl"):
        for line in (v7_dir / fn).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    # Audit all non-iconic, non-repair sources (SuperFit Toys4K, PartObjaverse, SuperDec, BrickGPT)
    targets = [
        r for r in rows
        if r.get("source") in (
            "superfit_toys4k",
            "superfit_partobjaverse_textured",
            "superdec_objaverse_cap3d",
            "brickgpt_stabletext2brick",
        )
    ]
    print(f"[Audit] Scoring {len(targets)} non-iconic v7 assemblies with batched SigLIP on MPS...", flush=True)

    judge = SigLIPVisualJudge(model_id="google/siglip-base-patch16-224")
    batch_size = 16
    results: list[dict[str, Any]] = []
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for b0 in range(0, len(targets), batch_size):
        batch = targets[b0 : b0 + batch_size]
        valid_items = []
        all_imgs = []
        for r in batch:
            code = strip_code_fences(r["messages"][2]["content"])
            try:
                canvas, _ = execute_pocketvoxel_code(code, res=64, track_parts=False)
                views = render_voxel_views(canvas, img_size=224, views=CANONICAL_VIEWS)
                imgs = [im for _, im in views]
                valid_items.append(r)
                all_imgs.extend(imgs)
            except Exception:
                results.append({"id": r["id"], "source": r["source"], "category": r["category"], "compiled": False, "r_vis": 0.0, "pos_cos": 0.0, "margin_cos": -1.0})

        if not valid_items:
            continue

        # Single batched GPU/MPS forward pass for 16 * 4 = 64 images!
        img_feats_all = judge._encode_images(all_imgs)  # [B*4, D]

        for bi, r in enumerate(valid_items):
            img_feats = img_feats_all[bi * 4 : (bi + 1) * 4]
            en_prompt = _extract_english_target(r)
            cat = r.get("category")
            pos_texts = _clean_prompt_for_siglip(en_prompt, category=cat)
            neg_texts = _select_active_negatives(en_prompt, category=cat)

            pos_feats = judge._encode_texts(pos_texts)
            neg_feats = judge._encode_texts(neg_texts)

            pos_mat = (img_feats @ pos_feats.T).cpu().numpy()
            pos_per_view = (0.70 * pos_mat[:, 0] + 0.30 * pos_mat[:, 1]) if pos_mat.shape[1] >= 2 else pos_mat[:, 0]
            pos_w = float(np.dot(pos_per_view, VIEW_WEIGHTS))
            pos_min = float(pos_per_view.min())

            neg_mat = (img_feats @ neg_feats.T).cpu().numpy()
            neg_by_d = VIEW_WEIGHTS @ neg_mat
            w_idx = int(np.argmax(neg_by_d))
            max_neg = float(neg_by_d[w_idx])
            margin = pos_w - max_neg

            r_abs = float(np.clip((pos_w - 0.085) / 0.105, 0.0, 1.0))
            r_mrg = float(np.clip((margin - 0.005) / 0.095, 0.0, 1.0))
            r_min = float(np.clip((pos_min - 0.070) / 0.105, 0.0, 1.0))
            r_vis = 0.45 * r_abs + 0.40 * r_mrg + 0.15 * r_min

            rec_out = {
                "id": r["id"],
                "source": r["source"],
                "category": cat,
                "lang": r.get("lang", "en"),
                "compiled": True,
                "pos_cos": round(pos_w, 4),
                "pos_min": round(pos_min, 4),
                "max_neg_cos": round(max_neg, 4),
                "margin_cos": round(margin, 4),
                "r_vis": round(r_vis, 4),
                "worst_neg": neg_texts[w_idx],
            }
            results.append(rec_out)
            by_src[r["source"]].append(rec_out)

        done = min(b0 + batch_size, len(targets))
        if done % 320 == 0 or done == len(targets):
            el = time.monotonic() - t0
            print(f"  ... {done}/{len(targets)} scored ({el:.1f}s, {done/max(el,1e-3):.1f} obj/s)", flush=True)

    out_jsonl = v8_dir / "v7_siglip_audit.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(x) for x in results) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {"total_scored": len(results), "elapsed_s": round(time.monotonic() - t0, 1), "by_source": {}}
    print("\n=== V7 DATASET SIGLIP VISUAL QUALITY AUDIT ===")
    for src, lst in sorted(by_src.items()):
        r_vals = [x["r_vis"] for x in lst]
        m_vals = [x["margin_cos"] for x in lst]
        p_vals = [x["pos_cos"] for x in lst]
        k_m0 = sum(1 for x in lst if x["margin_cos"] > 0.0 and x["pos_cos"] >= 0.095)
        k_m02 = sum(1 for x in lst if x["margin_cos"] >= 0.02 and x["pos_cos"] >= 0.105)
        k_vis25 = sum(1 for x in lst if x["r_vis"] >= 0.25)
        k_vis40 = sum(1 for x in lst if x["r_vis"] >= 0.40)
        s_rec = {
            "n": len(lst),
            "mean_pos_cos": round(float(np.mean(p_vals)), 4),
            "mean_margin": round(float(np.mean(m_vals)), 4),
            "mean_r_vis": round(float(np.mean(r_vals)), 4),
            "keep_margin_gt_0_pos_095": k_m0,
            "keep_margin_ge_02_pos_105": k_m02,
            "keep_r_vis_ge_025": k_vis25,
            "keep_r_vis_ge_040": k_vis40,
        }
        summary["by_source"][src] = s_rec
        print(
            f"  {src:32s} | n={len(lst):4d} | pos={s_rec['mean_pos_cos']:.3f} | margin={s_rec['mean_margin']:+.3f} | "
            f"R_vis={s_rec['mean_r_vis']:.3f} | keep(m>0)={k_m0:4d} | keep(vis>=.25)={k_vis25:4d} | keep(vis>=.40)={k_vis40:4d}"
        )

    (v8_dir / "v7_siglip_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
