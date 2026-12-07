"""Unified Local Visual-Semantic Critic using WePM-1.0-2B Mode E (256-d MRL) + Mode J (JEV)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    return round(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)), 4)


@dataclass
class CriticVerdict:
    visual_sim_256d: float
    p_accurate_multipart: float
    p_simplified_proxy: float
    p_broken_mismatch: float
    verdict: str
    proxy_gaming_suspected: bool
    composite_score: float
    critic_seconds: float
    repair_advice: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_visual_fidelity(
    vlm: Any,
    *,
    render_4view_path: str | Path,
    target_description: str,
    geom_reward: float,
    mesh_count: int,
    target_image_path: str | Path | None = None,
    target_emb_256: list[float] | None = None,
) -> CriticVerdict:
    """Scores a 4-view Blender render on visual similarity (Mode E) + structural accuracy (Mode J).

    Directly targets the Phase 3 Visual Audit finding: geometry-only RLVR can achieve high R_geom
    (0.93-1.00) while collapsing multi-part objects into a single-mesh `s3d.loft` proxy.
    """
    render_p = Path(render_4view_path)

    # 1. Mode E (256-d MRL Embedding): compare rendered 4-view against target image or target text
    e_render = vlm.embed(images=[render_p], dims=[256])
    t_embed = float(e_render.get("elapsed_seconds", 0.0))
    if target_emb_256 is not None:
        t_vec = target_emb_256
    elif target_image_path is not None:
        e_target = vlm.embed(images=[Path(target_image_path)], dims=[256])
        t_vec = e_target["embeddings"]["256"]
        t_embed += float(e_target.get("elapsed_seconds", 0.0))
    else:
        e_target = vlm.embed(text=f"3D CAD render of {target_description}", dims=[256])
        t_vec = e_target["embeddings"]["256"]
        t_embed += float(e_target.get("elapsed_seconds", 0.0))

    vis_sim = _cosine(e_render["embeddings"]["256"], t_vec)

    # 2. Mode J (JEV Structured Decision Head): detect accurate multi-part vs simplified proxy vs broken
    req = {
        "state": f"4-view 3D CAD render check. Target object: {target_description}.",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": (
                    "Does the rendered 3D model accurately match the target object's recognizable "
                    "silhouette and distinct parts?"
                ),
                "criteria": {
                    "accurate_multipart": (
                        "Matches the target silhouette closely and includes its essential distinct parts."
                    ),
                    "simplified_proxy": (
                        "Valid smooth 3D mesh, but missing key parts or collapsed into a generic single blob/cone/handle."
                    ),
                    "broken_mismatch": (
                        "Broken, degenerate, floating mess, or completely unrelated shape."
                    ),
                },
            }
        },
    }
    dec = vlm.decide(req, images=[render_p])
    t_dec = float(dec.get("elapsed_seconds", 0.0))
    probs = dec["answers"]["q"]["probabilities"]
    p_acc = round(float(probs.get("accurate_multipart", 0.0)), 4)
    p_proxy = round(float(probs.get("simplified_proxy", 0.0)), 4)
    p_brk = round(float(probs.get("broken_mismatch", 0.0)), 4)

    verdict = max(probs.items(), key=lambda kv: kv[1])[0]

    # Proxy-gaming detector: catches single-mesh collapse flagged by JEV or low cross-view visual sim
    proxy_suspected = (
        (verdict == "simplified_proxy" and p_proxy >= 0.45)
        or (mesh_count <= 1 and vis_sim < 0.74)
    )

    # Composite Closed-Loop Score in [0, 1]: balances execution/geometry + visual sim + JEV fidelity
    vis_norm = max(0.0, min(1.0, (vis_sim - 0.50) / 0.45))
    multipart_bonus = 0.05 if mesh_count >= 2 else 0.0
    composite = round(
        min(1.0, 0.45 * float(geom_reward) + 0.30 * vis_norm + 0.25 * p_acc + multipart_bonus),
        4,
    )

    if verdict == "broken_mismatch" or p_brk >= 0.35:
        advice = (
            "The rendered 3D geometry is broken or mismatched. Rebuild the silhouette cleanly with "
            "explicit aligned parts in `s3d.assembly(...)`."
        )
    elif proxy_suspected:
        advice = (
            f"Visual critic flagged a simplified single-part proxy (meshes={mesh_count}, "
            f"P(proxy)={p_proxy:.2f}, vis_sim={vis_sim:.2f}). Add the missing distinct sub-parts "
            f"(e.g., separate head/neck/blade/rim + body/handle) as separate meshes in `s3d.assembly(...)`."
        )
    else:
        advice = "Visual critic passed: silhouette and structural parts align cleanly with target."

    return CriticVerdict(
        visual_sim_256d=vis_sim,
        p_accurate_multipart=p_acc,
        p_simplified_proxy=p_proxy,
        p_broken_mismatch=p_brk,
        verdict=verdict,
        proxy_gaming_suspected=proxy_suspected,
        composite_score=composite,
        critic_seconds=round(t_embed + t_dec, 3),
        repair_advice=advice,
    )
