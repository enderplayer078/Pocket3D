"""E34: Test-Time Best-of-N (2D Reference & Multi-Backbone 3D) Automated Quality Judge.

Zero eager GPU/torch imports at module load. Evaluates:
  1. `score_2d_reference_candidates(...)`: ranks N candidate 2D reference renders (e.g., Z-Image-Turbo
     seeds) using Frozen SigLIP-224 prompt alignment + studio isolation/framing guard (rejects
     border-cropped limbs/wheels!) + edge clarity & contrast.
  2. `select_best_3d_backbone(...)`: ranks candidate 3D `.glb` assets from multiple backbones
     (e.g., Hunyuan3D vs TripoSG 1.5B vs TRELLIS 1.2B) using `asset_quality_gate.py` geometric/PBR
     compliance + multi-view Cycles AgX Frozen SigLIP prompt/quality alignment + sharpness telemetry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
SRC_DIR = ROOT / "src"


def _compute_2d_framing_and_sharpness(img_path: Path) -> dict[str, float]:
    """Measure clean studio isolation, border-crop safety, foreground fill ratio, and sharpness."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(str(img_path)).convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    # Estimate studio background from outer 10px frame
    border = np.concatenate(
        [
            rgb[:10, :].reshape(-1, 3),
            rgb[-10:, :].reshape(-1, 3),
            rgb[:, :10].reshape(-1, 3),
            rgb[:, -10:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    bg_std = float(np.std(border))
    dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=-1)
    fg = dist > 20.0
    fg_frac = float(fg.mean())

    # Border-touch penalty: penalize objects touching image edges (cropped wheels/handles!)
    edge_band = np.zeros((h, w), dtype=bool)
    edge_band[:4, :] = True
    edge_band[-4:, :] = True
    edge_band[:, :4] = True
    edge_band[:, -4:] = True
    border_touch_pct = float((fg & edge_band).sum() / max(int(edge_band.sum()), 1) * 100.0)
    crop_safety = max(0.0, 1.0 - border_touch_pct / 8.0)

    # Ideal studio framing fill is [0.18, 0.65]
    if 0.16 <= fg_frac <= 0.68:
        framing_score = 1.0
    elif fg_frac < 0.16:
        framing_score = max(0.0, fg_frac / 0.16)
    else:
        framing_score = max(0.0, 1.0 - (fg_frac - 0.68) / 0.30)

    # Studio background cleanliness (low border variance = clean backdrop)
    bg_clean = max(0.0, min(1.0, 1.0 - max(0.0, bg_std - 8.0) / 45.0))

    # Foreground sharpness & contrast
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sx * sx + sy * sy)
    fg_grad_p90 = float(np.percentile(grad[fg], 90)) if int(fg.sum()) > 100 else float(np.percentile(grad, 90))
    sharp_score = min(1.0, fg_grad_p90 / 110.0)

    return {
        "fg_fill_frac": round(fg_frac, 4),
        "border_touch_pct": round(border_touch_pct, 2),
        "crop_safety": round(crop_safety, 4),
        "framing_score": round(framing_score, 4),
        "bg_clean_score": round(bg_clean, 4),
        "edge_p90": round(fg_grad_p90, 2),
        "sharp_score": round(sharp_score, 4),
    }


def _unwrap_siglip_feat(x: Any) -> Any:
    if hasattr(x, "pooler_output") and x.pooler_output is not None:
        return x.pooler_output
    if hasattr(x, "last_hidden_state"):
        return x.last_hidden_state[:, 0]
    return x


def load_siglip_scorer(model_id: str = "google/siglip-base-patch16-224") -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModel, AutoProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(dev).eval()
    return proc, model, dev


def score_2d_reference_candidates(
    image_paths: list[Path | str],
    prompt: str,
    *,
    siglip_bundle: tuple[Any, Any, str] | None = None,
) -> dict[str, Any]:
    """Score N candidate 2D references for 3D reconstruction suitability and pick the Best-of-N winner."""
    import torch
    from PIL import Image

    own_model = siglip_bundle is None
    proc, model, dev = siglip_bundle if siglip_bundle is not None else load_siglip_scorer()

    paths = [Path(p) for p in image_paths]
    imgs = [Image.open(str(p)).convert("RGB") for p in paths]
    texts = [
        f"a crisp isolated studio product photograph of {prompt} on a clean plain background, centered, full object visible",
        "a clean centered studio 3D reference photo with sharp silhouette and zero cropped parts",
        "a blurry cropped cluttered photo with cut-off edges, harsh shadows, or distorted geometry",
    ]
    with torch.no_grad():
        t_in = proc(text=texts, padding="max_length", return_tensors="pt").to(dev)
        t_emb = _unwrap_siglip_feat(model.get_text_features(**t_in))
        t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
        i_in = proc(images=imgs, return_tensors="pt").to(dev)
        i_emb = _unwrap_siglip_feat(model.get_image_features(**i_in))
        i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
        sims = (i_emb @ t_emb.T).cpu().numpy()  # [N, 3]

    if own_model:
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    scored: list[dict[str, Any]] = []
    for idx, p in enumerate(paths):
        geo = _compute_2d_framing_and_sharpness(p)
        prompt_sim = float(sims[idx, 0])
        qual_margin = float(sims[idx, 1] - sims[idx, 2])
        # Normalized SigLIP components into [0, 1]
        prompt_norm = max(0.0, min(1.0, (prompt_sim + 0.05) / 0.25))
        qual_norm = max(0.0, min(1.0, (qual_margin + 0.05) / 0.20))
        composite = (
            0.40 * prompt_norm
            + 0.22 * qual_norm
            + 0.16 * geo["crop_safety"]
            + 0.10 * geo["framing_score"]
            + 0.06 * geo["bg_clean_score"]
            + 0.06 * geo["sharp_score"]
        )
        scored.append(
            {
                "index": idx,
                "path": str(p),
                "name": p.name,
                "siglip_prompt_sim": round(prompt_sim, 5),
                "siglip_quality_margin": round(qual_margin, 5),
                **geo,
                "composite_score": round(composite, 5),
            }
        )

    ranked = sorted(scored, key=lambda r: r["composite_score"], reverse=True)
    best = ranked[0]
    worst = ranked[-1]
    seed0 = scored[0]
    return {
        "prompt": prompt,
        "n_candidates": len(scored),
        "best_index": best["index"],
        "best_name": best["name"],
        "best_score": best["composite_score"],
        "seed0_score": seed0["composite_score"],
        "worst_score": worst["composite_score"],
        "gain_vs_seed0": round(best["composite_score"] - seed0["composite_score"], 5),
        "gain_vs_worst": round(best["composite_score"] - worst["composite_score"], 5),
        "candidates": scored,
    }


def select_best_3d_backbone(
    candidates: list[dict[str, Any]],
    prompt: str,
    *,
    siglip_bundle: tuple[Any, Any, str] | None = None,
) -> dict[str, Any]:
    """Select the highest-quality 3D candidate across multiple backbones (Hunyuan3D / TripoSG / TRELLIS).

    Each item in `candidates` provides:
      `{"backbone": str, "glb_path": str, "render_paths": list[str]}`
    """
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from eval.asset_quality_gate import audit_glb

    own_model = siglip_bundle is None
    proc, model, dev = siglip_bundle if siglip_bundle is not None else load_siglip_scorer()

    texts = [
        f"a crisp studio 3D model render of {prompt} with accurate proportions and clean surface detail",
        "a sharp photorealistic 3D asset with clean solid geometry, crisp edges, and well-defined materials",
        "a melted blobby low-detail 3D mesh with missing parts, distortion, or noisy artifacts",
    ]
    with torch.no_grad():
        t_in = proc(text=texts, padding="max_length", return_tensors="pt").to(dev)
        t_emb = _unwrap_siglip_feat(model.get_text_features(**t_in))
        t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)

    scored: list[dict[str, Any]] = []
    for cand in candidates:
        glb_p = Path(cand["glb_path"])
        gate = audit_glb(glb_p, require_pbr=False)
        rpaths = [Path(r) for r in cand["render_paths"]]
        imgs = [Image.open(str(r)).convert("RGB") for r in rpaths]
        with torch.no_grad():
            i_in = proc(images=imgs, return_tensors="pt").to(dev)
            i_emb = _unwrap_siglip_feat(model.get_image_features(**i_in))
            i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True)
            sims = (i_emb @ t_emb.T).cpu().numpy()

        prompt_sim = float(sims[:, 0].mean())
        qual_margin = float((sims[:, 1] - sims[:, 2]).mean())
        view_consistency = float(np.mean(i_emb.cpu().numpy() @ i_emb.cpu().numpy().T))

        # Foreground edge sharpness across views
        edges = []
        for im in imgs:
            arr = np.asarray(im, dtype=np.float32)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            edges.append(float(np.percentile(grad, 92)))
        edge_p92 = float(np.mean(edges))

        # Gate + PBR bonus
        gate_score = 1.0 if gate["passed"] else 0.35
        pbr_bonus = 1.0 if gate["materials"]["has_pbr_maps"] else 0.50
        prompt_norm = max(0.0, min(1.0, (prompt_sim + 0.04) / 0.22))
        qual_norm = max(0.0, min(1.0, (qual_margin + 0.02) / 0.18))
        sharp_norm = min(1.0, edge_p92 / 140.0)

        composite = (
            0.38 * prompt_norm
            + 0.27 * qual_norm
            + 0.15 * sharp_norm
            + 0.10 * gate_score
            + 0.10 * pbr_bonus
        )
        scored.append(
            {
                "backbone": cand["backbone"],
                "glb_path": str(glb_p),
                "gate_passed": gate["passed"],
                "has_pbr_maps": gate["materials"]["has_pbr_maps"],
                "mesh_count": gate["geometry"]["mesh_count"],
                "faces": gate["geometry"]["faces"],
                "siglip_prompt_sim": round(prompt_sim, 5),
                "siglip_quality_margin": round(qual_margin, 5),
                "view_consistency": round(view_consistency, 4),
                "edge_p92": round(edge_p92, 2),
                "composite_score": round(composite, 5),
            }
        )

    if own_model:
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    ranked = sorted(scored, key=lambda r: r["composite_score"], reverse=True)
    return {
        "prompt": prompt,
        "selected_backbone": ranked[0]["backbone"],
        "selected_score": ranked[0]["composite_score"],
        "margin_over_runner_up": round(ranked[0]["composite_score"] - ranked[1]["composite_score"], 5) if len(ranked) > 1 else 0.0,
        "candidates": ranked,
    }
