"""PocketVoxel v7 Verifier & Fast On-Policy GRPO-RLVR Reward Engine.

Academic Attribution (see docs/REFERENCES_AND_CREDITS.md):
  - BrickGPT (Pun et al., ICCV 2025 Best Paper / Marr Prize, MIT):
      3D connectivity & ground-support verification + exact offending-part rollback feedback.
  - VoxelCodeBench (Zheng & Bordes, arXiv:2604.02580) & LL3M (Lu et al., arXiv:2508.08228):
      Executable 3D spatial code evaluation & multi-view silhouette richness auditing.
  - Pocket3D Phase 11 Color Audit:
      Perceptual color-diversity enforcement preventing monochrome/gray #888888 collapse.

Runs in ~15-45 ms per rollout at res=64 on pure CPU (10x faster than Blender bpy rollouts!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy.ndimage import label

from src.voxel_3d.pocket_voxel import VoxelCanvas, execute_pocketvoxel_code


@dataclass
class VoxelAuditReport:
    compiled: bool
    error: str = ""
    res: int = 64
    exec_seconds: float = 0.0
    n_calls: int = 0
    occupied_voxels: int = 0
    fill_ratio: float = 0.0
    # BrickGPT-inspired connectivity & support stability
    n_components: int = 0
    main_component_ratio: float = 0.0
    floating_ratio: float = 1.0
    floating_part_indices: list[int] = None  # type: ignore[assignment]
    ground_contact_ratio: float = 0.0
    com_support_score: float = 0.0
    # Perceptual Color Audit
    n_distinct_colors: int = 0
    color_entropy: float = 0.0
    is_gray_monochrome: bool = True
    # 3D Silhouette & Proportion Richness
    aspect_sanity: float = 0.0
    silhouette_3view_score: float = 0.0
    x_symmetry_iou: float = 0.0
    # Unified GRPO Reward Breakdown
    r_compile: float = 0.0
    r_connected: float = 0.0
    r_color: float = 0.0
    r_geometry: float = 0.0
    r_concise: float = 0.0
    reward_total: float = 0.0
    passed: bool = False
    repair_feedback: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.floating_part_indices is None:
            self.floating_part_indices = []
        if self.repair_feedback is None:
            self.repair_feedback = []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_perceptual_colors(palette: list[tuple[int, int, int]], surface_counts: np.ndarray, dist_thresh: float = 28.0) -> tuple[int, float, bool]:
    """Cluster near-identical RGBs and compute perceptual diversity + monochrome gray flag."""
    active_ids = np.where(surface_counts > 0)[0]
    active_ids = active_ids[active_ids > 0]
    if len(active_ids) == 0:
        return 0, 0.0, True

    total = float(surface_counts[active_ids].sum())
    # Keep colors that cover at least 0.35% of surface voxels (ignore 1-pixel stray artifacts)
    kept = []
    for cid in active_ids:
        frac = float(surface_counts[cid]) / total
        if frac >= 0.0035:
            kept.append((cid, frac, np.asarray(palette[cid], dtype=np.float32)))
    if not kept:
        kept = [(int(active_ids[0]), 1.0, np.asarray(palette[int(active_ids[0])], dtype=np.float32))]

    # Greedy perceptual merge in weighted RGB space (redmean approx to CIELAB, ultra-fast)
    kept.sort(key=lambda x: x[1], reverse=True)
    clusters: list[tuple[np.ndarray, float]] = []
    for _, frac, rgb in kept:
        merged = False
        for i, (c_rgb, c_frac) in enumerate(clusters):
            rmean = 0.5 * (rgb[0] + c_rgb[0])
            dr, dg, db = rgb[0] - c_rgb[0], rgb[1] - c_rgb[1], rgb[2] - c_rgb[2]
            d = math.sqrt((2.0 + rmean / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - rmean) / 256.0) * db * db)
            if d < dist_thresh:
                clusters[i] = (c_rgb, c_frac + frac)
                merged = True
                break
        if not merged:
            clusters.append((rgb, frac))

    probs = np.asarray([f for _, f in clusters], dtype=np.float32)
    probs = probs / max(float(probs.sum()), 1e-8)
    entropy = float(-(probs * np.log2(np.maximum(probs, 1e-8))).sum())
    n_distinct = len(clusters)

    # Check if every cluster is dull gray (low saturation & only 1 color)
    max_sat = max(float(rgb.max() - rgb.min()) for rgb, _ in clusters)
    is_gray_mono = (n_distinct <= 1) and (max_sat < 22.0)
    return n_distinct, round(entropy, 3), is_gray_mono


def verify_voxel_canvas(canvas: VoxelCanvas, *, exec_seconds: float = 0.0) -> VoxelAuditReport:
    """Run BrickGPT-inspired connectivity/support verification + color & 3-view geometry audit."""
    g = canvas.grid
    R = canvas.res
    occ = g > 0
    n_vox = int(occ.sum())
    n_calls = len(canvas.calls)

    if n_vox < max(32, R // 2):
        return VoxelAuditReport(
            compiled=True,
            error="Too few occupied voxels (degenerate/empty geometry)",
            res=R,
            exec_seconds=exec_seconds,
            n_calls=n_calls,
            occupied_voxels=n_vox,
            repair_feedback=["Canvas produced almost no geometry; increase primitive radii/sizes within X,Y in [-1,1], Z in [0,2]."],
        )

    fill_ratio = float(n_vox) / float(R ** 3)

    # 1. BrickGPT-inspired 6-connected 3D component & floating-island analysis
    # Use 6-connectivity (face-adjacent) just like physical brick/voxel contact!
    struct6 = np.zeros((3, 3, 3), dtype=np.int32)
    struct6[1, 1, 1] = 1
    struct6[0, 1, 1] = struct6[2, 1, 1] = 1
    struct6[1, 0, 1] = struct6[1, 2, 1] = 1
    struct6[1, 1, 0] = struct6[1, 1, 2] = 1
    labeled, n_comp = label(occ, structure=struct6)
    comp_sizes = np.bincount(labeled.ravel())[1:]  # skip background 0
    main_label = int(np.argmax(comp_sizes)) + 1
    main_size = int(comp_sizes[main_label - 1])
    main_ratio = float(main_size) / float(n_vox)
    floating_ratio = 1.0 - main_ratio

    floating_parts: list[int] = []
    if n_comp > 1 and canvas.part_grid is not None:
        detached_mask = occ & (labeled != main_label)
        p_ids = np.unique(canvas.part_grid[detached_mask])
        floating_parts = [int(p) for p in p_ids if p > 0]

    # 2. Ground-contact & Center-of-Mass (CoM) support stability (BrickGPT intuition)
    xs, ys, zs = np.where(occ)
    z_min, z_max = int(zs.min()), int(zs.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    dx = max(1, x_max - x_min + 1)
    dy = max(1, y_max - y_min + 1)
    dz = max(1, z_max - z_min + 1)

    # Support footprint within bottom 2 voxel layers above z_min
    foot_mask = occ[:, :, z_min : min(R, z_min + 2)].any(axis=2)
    fx, fy = np.where(foot_mask)
    ground_contact_ratio = float(len(fx)) / float(max(1, dx * dy))
    com_x, com_y = float(xs.mean()), float(ys.mean())
    if len(fx) > 0:
        # Distance of CoM XY projection to support footprint AABB normalized by bbox span
        f_xmin, f_xmax = float(fx.min()), float(fx.max())
        f_ymin, f_ymax = float(fy.min()), float(fy.max())
        ox = max(0.0, f_xmin - com_x, com_x - f_xmax) / max(dx, 1.0)
        oy = max(0.0, f_ymin - com_y, com_y - f_ymax) / max(dy, 1.0)
        com_support = max(0.0, 1.0 - 2.5 * math.hypot(ox, oy))
    else:
        com_support = 0.0

    # 3. Exposed surface color diversity audit
    pad = np.pad(occ, 1, mode="constant", constant_values=False)
    exposed_mask = occ & (
        (~pad[0:R, 1 : R + 1, 1 : R + 1])
        | (~pad[2 : R + 2, 1 : R + 1, 1 : R + 1])
        | (~pad[1 : R + 1, 0:R, 1 : R + 1])
        | (~pad[1 : R + 1, 2 : R + 2, 1 : R + 1])
        | (~pad[1 : R + 1, 1 : R + 1, 0:R])
        | (~pad[1 : R + 1, 1 : R + 1, 2 : R + 2])
    )
    surface_counts = np.bincount(g[exposed_mask].ravel(), minlength=len(canvas.palette))
    n_distinct_colors, color_entropy, is_gray_mono = _count_perceptual_colors(canvas.palette, surface_counts)

    # 4. 3-View Orthographic Silhouette Richness & Aspect Sanity
    max_span = float(max(dx, dy, dz))
    min_span = float(min(dx, dy, dz))
    # Reject paper-thin 2D pancakes or needle spikes (unless thinness is modest)
    aspect_ratio = min_span / max_span
    aspect_sanity = float(np.clip((aspect_ratio - 0.06) / 0.22, 0.0, 1.0))

    # Scale sanity: object should occupy a meaningful fraction of canonical space (at least 30% of grid span)
    span_sanity = float(np.clip((max_span / float(R) - 0.18) / 0.42, 0.0, 1.0))

    # 3 orthographic silhouettes: Front (XZ), Side (YZ), Top (XY)
    sil_f = occ.any(axis=1)  # (R, R)
    sil_s = occ.any(axis=0)
    sil_t = occ.any(axis=2)
    sil_scores = []
    for sil in (sil_f, sil_s, sil_t):
        area = float(sil.sum())
        if area < 4:
            sil_scores.append(0.0)
            continue
        # Perimeter-to-area complexity (rewards interesting articulated silhouettes over bare cubes)
        perim = float(np.abs(np.diff(sil.astype(np.int8), axis=0)).sum() + np.abs(np.diff(sil.astype(np.int8), axis=1)).sum())
        iso_ratio = perim / max(4.0 * math.sqrt(area), 1.0)
        # Ideal articulated silhouette has iso_ratio in ~1.05..2.2; bare square is ~1.0
        s_val = float(np.clip(0.55 + 0.45 * np.clip((iso_ratio - 0.92) / 0.65, 0.0, 1.0), 0.0, 1.0))
        sil_scores.append(s_val)
    sil_3view = float(np.mean(sil_scores)) * span_sanity

    # 5. Bilateral X-Symmetry IoU (diagnostic metric)
    occ_flip = occ[::-1, :, :]
    inter = int((occ & occ_flip).sum())
    union = int((occ | occ_flip).sum())
    x_sym_iou = float(inter) / float(max(1, union))

    # ------------------------------------------------------------------
    # Unified GRPO-RLVR Reward (exact match to POCKETVOXEL_V7_MASTER_PLAN)
    # ------------------------------------------------------------------
    r_compile = 1.0 if (n_vox >= 64 and fill_ratio <= 0.78) else 0.5
    # BrickGPT connectivity + support score (strictly penalize ANY floating component >= 8 voxels!)
    significant_extra = int((comp_sizes >= 8).sum()) - 1
    if n_comp == 1 or significant_extra <= 0:
        comp_pen = 1.0
    else:
        comp_pen = max(0.0, main_ratio - 0.25 * min(significant_extra, 3))
    r_connected = 0.78 * comp_pen + 0.22 * com_support
    # Color richness score (0.0 if monochrome gray!)
    if is_gray_mono:
        r_color = 0.0
    else:
        c_count_score = float(np.clip((n_distinct_colors - 1.0) / 3.0, 0.25, 1.0))
        c_ent_score = float(np.clip(color_entropy / 1.4, 0.15, 1.0))
        r_color = 0.55 * c_count_score + 0.45 * c_ent_score
    # 3D Geometry richness
    vol_ok = 1.0 if 0.012 <= fill_ratio <= 0.58 else max(0.2, 1.0 - abs(fill_ratio - 0.20) * 1.5)
    r_geometry = 0.35 * aspect_sanity + 0.40 * sil_3view + 0.25 * vol_ok
    # Concise expressive primitive count (ideal 8..38 calls)
    if 6 <= n_calls <= 40:
        r_concise = 1.0
    elif n_calls < 6:
        r_concise = max(0.2, n_calls / 6.0)
    else:
        r_concise = max(0.3, 1.0 - (n_calls - 40) * 0.025)

    reward_total = (
        0.15 * r_compile
        + 0.30 * r_connected
        + 0.20 * r_color
        + 0.20 * r_geometry
        + 0.15 * r_concise
    )

    feedback: list[str] = []
    if significant_extra > 0:
        if floating_parts:
            feedback.append(
                f"Floating detached geometry detected ({n_comp} components, {floating_ratio*100:.2f}% detached) "
                f"in primitive call(s) #{floating_parts[:5]}. Shift or overlap them slightly so all parts form 1 solid connected object."
            )
        else:
            feedback.append(f"Floating detached geometry detected ({n_comp} components, {floating_ratio*100:.2f}% detached). Connect all parts solidly.")
    if is_gray_mono or n_distinct_colors < 2:
        feedback.append(f"Too monochrome ({n_distinct_colors} color). Add distinct realistic multi-part hex colors for body, trim, accents, or eyes.")
    if aspect_sanity < 0.5:
        feedback.append("Object looks overly flat/thin along one axis; add realistic 3D depth/thickness.")
    if span_sanity < 0.5:
        feedback.append("Object is too small inside canonical space; scale it to span roughly [-0.7, +0.7] in X/Y and [0.0, 1.6] in Z.")
    if com_support < 0.45:
        feedback.append("Center of mass overhangs base support significantly; widen or align base/feet underneath the body.")

    passed = (significant_extra <= 0) and (not is_gray_mono) and (reward_total >= 0.72)

    return VoxelAuditReport(
        compiled=True,
        res=R,
        exec_seconds=exec_seconds,
        n_calls=n_calls,
        occupied_voxels=n_vox,
        fill_ratio=round(fill_ratio, 4),
        n_components=int(n_comp),
        main_component_ratio=round(main_ratio, 4),
        floating_ratio=round(floating_ratio, 4),
        floating_part_indices=floating_parts,
        ground_contact_ratio=round(ground_contact_ratio, 4),
        com_support_score=round(com_support, 4),
        n_distinct_colors=int(n_distinct_colors),
        color_entropy=color_entropy,
        is_gray_monochrome=is_gray_mono,
        aspect_sanity=round(aspect_sanity, 4),
        silhouette_3view_score=round(sil_3view, 4),
        x_symmetry_iou=round(x_sym_iou, 4),
        r_compile=round(r_compile, 4),
        r_connected=round(r_connected, 4),
        r_color=round(r_color, 4),
        r_geometry=round(r_geometry, 4),
        r_concise=round(r_concise, 4),
        reward_total=round(reward_total, 4),
        passed=passed,
        repair_feedback=feedback,
    )


def evaluate_pocketvoxel_code(code: str, *, res: int = 64) -> tuple[VoxelAuditReport, VoxelCanvas | None]:
    """Execute & verify a PocketVoxel script in one call (used by GRPO-RLVR & Live Studio)."""
    try:
        canvas, dt = execute_pocketvoxel_code(code, res=res, track_parts=True)
    except Exception as exc:
        return (
            VoxelAuditReport(
                compiled=False,
                error=f"{type(exc).__name__}: {exc}",
                res=res,
                repair_feedback=[f"Syntax/runtime error: {type(exc).__name__}: {exc}. Fix the Python code and only use valid VoxelCanvas methods."],
            ),
            None,
        )
    return verify_voxel_canvas(canvas, exec_seconds=dt), canvas
