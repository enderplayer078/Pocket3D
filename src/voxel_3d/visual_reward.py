"""PocketVoxel v8 — Multi-View SigLIP Visual-Semantic Reward Engine (Fixes F11).

Solves `F11` (Geometry-Only GRPO Reward-Vision Misalignment discovered in E08):
  In E08, abstract blobs (`biplane 1.0/10`, `elephant 1.5/10`, `trumpet 1.5/10`) still
  earned `R_geom = 0.84-1.00` from pure geometric/color heuristics.

This module pairs our ~25 ms pure-NumPy 4-view studio renderer (`fast_render.py`) with a
frozen SigLIP / SigLIP-2 vision-language encoder (~0.42 GB in BF16, zero Blender needed!)
to evaluate BOTH:
  1. Absolute multi-view visual-text semantic alignment (`r_vis_abs`):
     Does the rendered 3D voxel object actually match the requested target prompt across
     Front-3/4, Front, Side, and Back-3/4 views?
  2. Discriminative anti-hack margin (`r_vis_margin`):
     Does it match the target prompt significantly BETTER than a bank of hard-negative
     distractors (abstract stacked blocks, random blobs, generic sphere/cube, AND
     common prior-bleed archetypes like T-Rex dinosaur / penguin / pokeball — excluding
     any distractor overlapping the target prompt)?
  3. 360-degree view consistency (`r_vis_minview`):
     Penalizes 2D front-only facades whose side/back views collapse.

Works identically on Apple Silicon M4 (MPS/CPU) AND Colab Pro CUDA (L4/A100).
Always respects `HF_HOME="/Volumes/A/AI Workshop II/cache/hf"`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/Volumes/A/AI Workshop II/cache/hf")

from src.voxel_3d.fast_render import CANONICAL_VIEWS, render_voxel_views
from src.voxel_3d.pocket_voxel import VoxelCanvas
from src.voxel_3d.verifier import VoxelAuditReport, evaluate_pocketvoxel_code


# Hard negative distractors that catch reward hacking & Iconic-20 prior bleed (F11 + F12)
HARD_NEGATIVES: list[tuple[str, tuple[str, ...]]] = [
    ("a 3D voxel model of an abstract stack of random colorful geometric blocks", ()),
    ("an unrecognizable amorphous 3D voxel lump with no clear object shape", ()),
    ("a plain solid colored 3D sphere or simple cube", ("ball", "sphere", "cube", "rubik", "planet")),
    ("a 3D voxel green cartoon dinosaur with snout and eyes", ("dino", "dinosaur", "t-rex", "trex", "dragon", "lizard")),
    ("a 3D voxel black and white penguin bird", ("penguin", "bird", "owl", "duck", "chicken")),
    ("a 3D voxel red and white pokeball sphere", ("pokeball", "poke ball", "great ball", "master ball", "ultra ball")),
    ("a 3D voxel pile of dark brown rectangular boxes", ("chest", "box", "crate", "cabinet")),
]

# View importance weights: Hero 3/4 (0.35), Front (0.25), Side (0.25), Back-3/4 (0.15)
VIEW_WEIGHTS = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float32)


@dataclass
class VisualRewardReport:
    compiled: bool
    r_geom: float = 0.0
    r_vis_abs: float = 0.0
    r_vis_margin: float = 0.0
    r_vis_minview: float = 0.0
    r_vis_total: float = 0.0
    r_v8_total: float = 0.0
    pos_cos_mean: float = 0.0
    pos_cos_per_view: list[float] = None  # type: ignore[assignment]
    max_neg_cos: float = 0.0
    worst_neg_text: str = ""
    margin_cos: float = 0.0
    has_params: bool = False
    passed_v8: bool = False
    error: str = ""

    def __post_init__(self) -> None:
        if self.pos_cos_per_view is None:
            self.pos_cos_per_view = []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_prompt_for_siglip(prompt: str, category: str | None = None) -> list[str]:
    """Build 2 complementary concise English visual queries for SigLIP (64-token max)."""
    p = re.sub(r"\s+", " ", (prompt or "").strip())
    # Strip boilerplate instruction wrappers if present
    for marker in (
        "Create a detailed, recognizable, 360-degree-solid stylized 3D PocketVoxel model of:",
        "Create a physically stable, connected stylized 3D PocketVoxel brick-block model of:",
        "Output ONLY the clean",
        "Build in high-craft iconic style",
    ):
        if marker in p:
            if marker.startswith("Create"):
                p = p.split(marker, 1)[1].strip()
            else:
                p = p.split(marker, 1)[0].strip()
    p_short = p[:220].strip().rstrip(".")
    queries = [f"a 3D voxel model of {p_short}"]
    if category:
        cat_clean = category.replace("_", " ").strip()
        if cat_clean and cat_clean.lower() not in ("object", "partobjaverse", "objaverse object", "brick structure", "living creature", "fantasy character", "instrument vehicle", "collectible toy", "food everyday"):
            queries.append(f"a colorful 3D voxel toy {cat_clean} on a clean studio background")
    return queries


def _select_active_negatives(prompt: str, category: str | None = None) -> list[str]:
    hay = f"{prompt or ''} {category or ''}".lower()
    active = []
    for neg_txt, excl_keywords in HARD_NEGATIVES:
        if any(kw in hay for kw in excl_keywords):
            continue
        active.append(neg_txt)
    return active


class SigLIPVisualJudge:
    """Frozen multi-view SigLIP/SigLIP-2 visual semantic judge for PocketVoxel v8."""

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        img_size: int = 224,
    ) -> None:
        from transformers import AutoModel, AutoProcessor

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.dtype = dtype
        self.model_id = model_id
        self.img_size = int(img_size)

        self.processor = AutoProcessor.from_pretrained(model_id)
        try:
            self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(self.device)
        except TypeError:
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Small LRU-style cache for text embeddings so GRPO G=4 rollouts encode text once!
        self._text_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            inputs = self.processor(
                text=missing,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self.model.get_text_features(**inputs)
            feats = out.pooler_output if hasattr(out, "pooler_output") else out
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            for t, f in zip(missing, feats):
                if len(self._text_cache) > 2048:
                    self._text_cache.clear()
                self._text_cache[t] = f.detach()
        return torch.stack([self._text_cache[t] for t in texts], dim=0)  # [T, D]

    @torch.no_grad()
    def _encode_images(self, pil_images: list[Any]) -> torch.Tensor:
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self.dtype)
        out = self.model.get_image_features(pixel_values=pixel_values)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        feats = feats.float()
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # [V, D]

    @torch.no_grad()
    def score_canvas(
        self,
        canvas: VoxelCanvas,
        prompt_en: str,
        *,
        category: str | None = None,
        geom_report: VoxelAuditReport | None = None,
        has_params: bool = True,
        geom_weight: float = 0.35,
        vis_weight: float = 0.65,
    ) -> VisualRewardReport:
        """Render 4 studio views of `canvas` and compute unified v8 Visual-Geometric reward."""
        views = render_voxel_views(canvas, img_size=self.img_size, views=CANONICAL_VIEWS)
        pil_imgs = [im for _, im in views]

        pos_texts = _clean_prompt_for_siglip(prompt_en, category=category)
        neg_texts = _select_active_negatives(prompt_en, category=category)

        img_feats = self._encode_images(pil_imgs)                 # [4, D]
        pos_feats = self._encode_texts(pos_texts)                 # [P, D]
        neg_feats = self._encode_texts(neg_texts)                 # [N, D]

        # Per-view cosine similarity against best positive phrasing (force float32 inside autocast!)
        pos_sims_mat = (img_feats.float() @ pos_feats.float().T).float().cpu().numpy()    # [4, P]
        # Blend full-description match (0.70) + concise category match (0.30) when both present
        if pos_sims_mat.shape[1] >= 2:
            pos_per_view = 0.70 * pos_sims_mat[:, 0] + 0.30 * pos_sims_mat[:, 1]
        else:
            pos_per_view = pos_sims_mat[:, 0]

        pos_weighted = float(np.dot(pos_per_view, VIEW_WEIGHTS[: len(pos_per_view)]))
        pos_minview = float(pos_per_view.min())

        # Hard-negative cosine similarity: take worst (highest) distractor across mean view embedding
        neg_sims_mat = (img_feats.float() @ neg_feats.float().T).float().cpu().numpy()    # [4, N]
        neg_by_distractor = VIEW_WEIGHTS[: len(pos_per_view)] @ neg_sims_mat  # [N]
        worst_idx = int(np.argmax(neg_by_distractor))
        max_neg_cos = float(neg_by_distractor[worst_idx])
        worst_neg_text = neg_texts[worst_idx]

        # Margin: positive similarity minus strongest hard-negative distractor!
        margin_cos = pos_weighted - max_neg_cos

        # Calibrated [0, 1] sub-rewards for SigLIP-base-224 cosine space (validated on E08 + Iconic-20):
        # Poor/abstract lumps: pos_cos ~0.00..0.09, margin ~-0.06..+0.02
        # Recognizable craft:  pos_cos ~0.13..0.20, margin ~+0.06..+0.15
        r_vis_abs = float(np.clip((pos_weighted - 0.085) / 0.105, 0.0, 1.0))
        r_vis_margin = float(np.clip((margin_cos - 0.005) / 0.095, 0.0, 1.0))
        r_vis_minview = float(np.clip((pos_minview - 0.070) / 0.105, 0.0, 1.0))

        r_vis_total = 0.45 * r_vis_abs + 0.40 * r_vis_margin + 0.15 * r_vis_minview

        # Combine with deterministic BrickGPT geometric + color + connectivity gate
        r_geom = float(geom_report.reward_total) if (geom_report and geom_report.compiled) else 1.0
        gate = 1.0
        if geom_report is not None:
            if not geom_report.compiled:
                gate = 0.0
            else:
                if geom_report.is_gray_monochrome:
                    gate *= 0.40
                if geom_report.floating_ratio > 0.02:
                    gate *= max(0.35, 1.0 - 2.0 * geom_report.floating_ratio)
                if not has_params:
                    gate *= 0.90

        r_v8_total = gate * (geom_weight * r_geom + vis_weight * r_vis_total)
        passed_v8 = (
            (geom_report is None or geom_report.passed)
            and r_vis_total >= 0.50
            and margin_cos >= 0.015
        )

        return VisualRewardReport(
            compiled=True,
            r_geom=round(r_geom, 4),
            r_vis_abs=round(r_vis_abs, 4),
            r_vis_margin=round(r_vis_margin, 4),
            r_vis_minview=round(r_vis_minview, 4),
            r_vis_total=round(r_vis_total, 4),
            r_v8_total=round(r_v8_total, 4),
            pos_cos_mean=round(pos_weighted, 4),
            pos_cos_per_view=[round(float(x), 4) for x in pos_per_view],
            max_neg_cos=round(max_neg_cos, 4),
            worst_neg_text=worst_neg_text,
            margin_cos=round(margin_cos, 4),
            has_params=has_params,
            passed_v8=passed_v8,
        )

    def evaluate_code(
        self,
        code: str,
        prompt_en: str,
        *,
        category: str | None = None,
        res: int = 64,
    ) -> tuple[VisualRewardReport, VoxelAuditReport, VoxelCanvas | None]:
        """One-shot execution + BrickGPT geometry verifier + 4-view SigLIP visual reward."""
        rep, canvas = evaluate_pocketvoxel_code(code, res=res)
        if not rep.compiled or canvas is None:
            return VisualRewardReport(compiled=False, error=rep.error), rep, None
        has_params = ("PARAMS" in code) and ("def build(v, P" in code)
        vrep = self.score_canvas(
            canvas,
            prompt_en,
            category=category,
            geom_report=rep,
            has_params=has_params,
        )
        return vrep, rep, canvas
