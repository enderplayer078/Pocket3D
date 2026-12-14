"""Pocket3D v6 — Deterministic CIELAB Color-Diversity & Region-Color Audit (Zero-VLM, <0.15s).

Prevents Stage-3 Vision-Diff VLM sycophancy (such as Master Ball gen_2d996733 passing Round 1
at C=0.91 despite collapsing into 100% monochrome purple with missing white bottom, pink bumps,
black equator, and front button!).

Computes:
  1. Dominant foreground color clusters in CIELAB from the target 2D reference image
  2. Dominant object color clusters in CIELAB from the rendered 3D FRONT view
     (using border-connected flood fill so white/light 3D surfaces are NOT mistaken for studio bg!)
  3. Lighting-tolerant CIELAB color distance (dE_lit) between every significant target color
     and the closest rendered 3D color
  4. Monochrome collapse detection + exact missing-hex repair prompt for Stage-2 Coder
"""
from __future__ import annotations

import re
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Pure-NumPy sRGB -> CIELAB (D65) Conversion (zero extra dependencies!)
# ---------------------------------------------------------------------------
def _rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert [..., 3] RGB (0..255 float/uint8) to CIELAB [..., 3]."""
    c = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    # sRGB to CIE XYZ (D65)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041

    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _lab_dist_lit(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Lighting-tolerant CIELAB distance (slightly downweights L* for studio shading, preserves chroma)."""
    dL = 0.62 * float(lab1[0] - lab2[0])
    da = float(lab1[1] - lab2[1])
    db = float(lab1[2] - lab2[2])
    return float(np.sqrt(dL * dL + da * da + db * db))


def _border_flood_bg_mask(rgb: np.ndarray, tol: float = 16.0, ignore_top_left: bool = False) -> np.ndarray:
    """Return True for background pixels connected to image borders with uniform color."""
    H, W, _ = rgb.shape
    # Sample border pixels (skip dark Cycles label pill in top-left if requested)
    border_pts = [rgb[-1, :], rgb[:, -1]]
    if ignore_top_left:
        border_pts.append(rgb[0, W // 2 :])
        border_pts.append(rgb[H // 3 :, 0])
    else:
        border_pts.append(rgb[0, :])
        border_pts.append(rgb[:, 0])
    b_all = np.concatenate(border_pts, axis=0).astype(np.float32)
    bg_med = np.median(b_all, axis=0)

    diff = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
    cand = diff <= tol
    bg = np.zeros((H, W), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    # Seed from all 4 borders
    for x in range(W):
        if cand[0, x] and not bg[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if cand[H - 1, x] and not bg[H - 1, x]:
            bg[H - 1, x] = True
            q.append((H - 1, x))
    for y in range(H):
        if cand[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if cand[y, W - 1] and not bg[y, W - 1]:
            bg[y, W - 1] = True
            q.append((y, W - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < H and 0 <= nx < W and not bg[ny, nx] and cand[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    return bg


def _cluster_dominant_lab(
    rgb_pts: np.ndarray,
    *,
    k: int = 6,
    merge_de: float = 16.0,
    min_pct: float = 3.5,
) -> list[dict[str, Any]]:
    """Deterministic K-Means in CIELAB with perceptual cluster merging."""
    if len(rgb_pts) < 40:
        return []
    rng = np.random.default_rng(42)
    if len(rgb_pts) > 3500:
        idx = rng.choice(len(rgb_pts), 3500, replace=False)
        sample_rgb = rgb_pts[idx].astype(np.float32)
    else:
        sample_rgb = rgb_pts.astype(np.float32)

    sample_lab = _rgb_to_lab(sample_rgb)
    kk = min(k, len(sample_lab))

    # K-Means++ deterministic init in Lab space
    centers = [sample_lab[int(np.argmax(np.linalg.norm(sample_lab - sample_lab.mean(axis=0), axis=1)))]]
    for _ in range(1, kk):
        d2 = np.min([np.sum((sample_lab - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(sample_lab[int(np.argmax(d2))])
    c_arr = np.stack(centers, axis=0)

    for _ in range(14):
        d = np.sum((sample_lab[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d, axis=1)
        for ci in range(kk):
            m = lbl == ci
            if np.any(m):
                c_arr[ci] = sample_lab[m].mean(axis=0)

    d = np.sum((sample_lab[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
    lbl = np.argmin(d, axis=1)

    raw_clusters: list[dict[str, Any]] = []
    total = float(len(sample_lab))
    for ci in range(kk):
        m = lbl == ci
        cnt = int(m.sum())
        if cnt < 10:
            continue
        rgb_m = np.median(sample_rgb[m], axis=0)
        lab_m = _rgb_to_lab(rgb_m)
        r, g, b = [int(np.clip(round(x), 0, 255)) for x in rgb_m]
        raw_clusters.append({
            "hex": f"#{r:02x}{g:02x}{b:02x}",
            "rgb": [r, g, b],
            "lab": [round(float(x), 2) for x in lab_m],
            "pct": 100.0 * cnt / total,
            "count": cnt,
        })
    raw_clusters.sort(key=lambda x: x["pct"], reverse=True)

    # Greedily merge perceptually near-identical clusters (e.g., shaded vs lit same plastic!)
    merged: list[dict[str, Any]] = []
    for cl in raw_clusters:
        cl_lab = np.array(cl["lab"], dtype=np.float32)
        absorbed = False
        for mc in merged:
            mc_lab = np.array(mc["lab"], dtype=np.float32)
            if _lab_dist_lit(cl_lab, mc_lab) < merge_de:
                # Merge area into dominant cluster
                mc["pct"] += cl["pct"]
                mc["count"] += cl["count"]
                absorbed = True
                break
        if not absorbed:
            merged.append(dict(cl))

    out = [
        {
            "hex": c["hex"],
            "rgb": c["rgb"],
            "lab": c["lab"],
            "pct": round(float(c["pct"]), 1),
        }
        for c in merged
        if c["pct"] >= min_pct
    ]
    out.sort(key=lambda x: x["pct"], reverse=True)
    return out


def extract_target_color_regions(image_path: Path) -> list[dict[str, Any]]:
    im = Image.open(image_path).convert("RGBA")
    im.thumbnail((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    if int(alpha.min()) < 220:
        fg_mask = alpha > 160
    else:
        bg_mask = _border_flood_bg_mask(rgb, tol=18.0, ignore_top_left=False)
        fg_mask = ~bg_mask

    pts = rgb[fg_mask]
    if len(pts) < 60:
        pts = rgb.reshape(-1, 3)
    return _cluster_dominant_lab(pts, k=6, merge_de=18.0, min_pct=4.5)


def extract_render_front_colors(render_4view_path: Path) -> list[dict[str, Any]]:
    """Extract dominant object colors from the FRONT panel of a 4-view render (top-right tile)."""
    im = Image.open(render_4view_path).convert("RGB")
    W, H = im.size
    # Standard 4-view sheet layout: [ISO (TL) | FRONT (TR)] / [SIDE (BL) | TOP (BR)]
    if abs(W - H) < 40 and W >= 256:
        front_tile = im.crop((W // 2, 0, W, H // 2))
    elif W > int(H * 2.2):
        # Side-by-side 3-panel diff strip: [TARGET | 3D FRONT | 3D ISO]
        front_tile = im.crop((W // 3, 0, (2 * W) // 3, H))
    else:
        front_tile = im

    front_tile = front_tile.resize((160, 160), Image.Resampling.BILINEAR)
    rgb = np.asarray(front_tile, dtype=np.uint8)

    # Mask out the dark Cycles label badge in top-left corner (~top 12%, left 45%)
    bg_mask = _border_flood_bg_mask(rgb, tol=14.0, ignore_top_left=True)
    # Exclude label badge & soft shadow floor edge near bottom corners
    label_mask = np.zeros(rgb.shape[:2], dtype=bool)
    label_mask[:22, :72] = True
    fg_mask = (~bg_mask) & (~label_mask)

    # Also filter out pure soft shadow-catcher gray pixels on the studio floor (very close to border median)
    border_med = np.median(np.concatenate([rgb[-1, :], rgb[:, -1]], axis=0).astype(np.float32), axis=0)
    # Only drop pixels below bottom 82% that are strictly neutral floor shadow (low chroma & darker than bg)
    lab_img = _rgb_to_lab(rgb)
    chroma = np.sqrt(lab_img[:, :, 1] ** 2 + lab_img[:, :, 2] ** 2)
    yy = np.arange(rgb.shape[0])[:, None]
    floor_shadow = (yy > int(rgb.shape[0] * 0.80)) & (chroma < 4.0) & (np.linalg.norm(rgb.astype(np.float32) - border_med[None, None, :], axis=2) < 42.0)
    fg_mask &= ~floor_shadow

    pts = rgb[fg_mask]
    if len(pts) < 40:
        pts = rgb[~label_mask]
    return _cluster_dominant_lab(pts, k=6, merge_de=15.0, min_pct=2.5)


def count_unique_code_hex_colors(code: str) -> list[str]:
    """Count distinct hex color literals assigned in Python CAD script."""
    if not code:
        return []
    found = re.findall(r"#[0-9a-fA-F]{6}\b", code)
    uniq = sorted({h.lower() for h in found})
    return uniq


def audit_color_fidelity(
    *,
    target_image_path: Path,
    render_4view_path: Path,
    code: str = "",
    mesh_count: int = 1,
    match_de_threshold: float = 26.0,
    min_coverage: float = 0.58,
) -> dict[str, Any]:
    """Deterministic CIELAB color-diversity audit blocking monochrome collapse & missing accents."""
    target_colors = extract_target_color_regions(target_image_path)
    render_colors = extract_render_front_colors(render_4view_path)
    code_hexes = count_unique_code_hex_colors(code)

    if not target_colors:
        return {
            "passed": True,
            "monochrome_collapse": False,
            "color_coverage": 1.0,
            "target_colors": [],
            "render_colors": render_colors,
            "missing_colors": [],
            "code_unique_hex_count": len(code_hexes),
            "repair_instruction": "",
        }

    total_pct = sum(c["pct"] for c in target_colors)
    matched_pct = 0.0
    missing_colors: list[dict[str, Any]] = []

    for tc in target_colors:
        t_lab = np.array(tc["lab"], dtype=np.float32)
        if render_colors:
            min_de = min(_lab_dist_lit(t_lab, np.array(rc["lab"], dtype=np.float32)) for rc in render_colors)
        else:
            min_de = 999.0
        if min_de <= match_de_threshold:
            matched_pct += tc["pct"]
        else:
            missing_colors.append({
                "hex": tc["hex"],
                "pct": tc["pct"],
                "min_dE": round(min_de, 1),
            })

    coverage = round(matched_pct / max(total_pct, 1e-4), 4)
    multi_color_target = len(target_colors) >= 2
    monochrome_render = len(render_colors) <= 1
    single_hex_code = (mesh_count >= 3 and len(code_hexes) <= 1 and len(code) > 80)

    monochrome_collapse = bool(
        (multi_color_target and monochrome_render)
        or (multi_color_target and single_hex_code)
    )
    # Fail if monochrome collapse OR major target colors (>42% area) are missing!
    passed = (not monochrome_collapse) and (coverage >= min_coverage)

    repair_instruction = ""
    if not passed:
        miss_str = ", ".join(f"{m['hex']} ({m['pct']}% of target)" for m in missing_colors[:4])
        tgt_str = ", ".join(f"{c['hex']} ({c['pct']}%)" for c in target_colors[:5])
        if monochrome_collapse:
            repair_instruction = (
                f"CRITICAL COLOR-AUDIT FAILURE — MONOCHROME COLLAPSE DETECTED!\n"
                f"Target 2D image has {len(target_colors)} distinct color regions ({tgt_str}), "
                f"but your 3D model rendered with only {len(render_colors)} color ({len(code_hexes)} hex in code; coverage={coverage:.2f}).\n"
                f"MISSING COLORS TO APPLY IMMEDIATELY: {miss_str or tgt_str}.\n"
                f"FIX REQUIRED: Assign SEPARATE top-level hex color constants and SEPARATE `pk.pbr(part, ..., color=...)` "
                f"calls for each distinct region (e.g., upper dome, lower dome, middle band/equator, front button, accent stripes/bumps). "
                f"NEVER apply one single color to all parts!"
            )
        else:
            repair_instruction = (
                f"COLOR-AUDIT FAILURE — MISSING KEY TARGET COLORS (coverage={coverage:.2f} < {min_coverage:.2f}):\n"
                f"Missing prominent colors from Target 2D image: {miss_str}.\n"
                f"Expected target palette: {tgt_str}.\n"
                f"FIX REQUIRED: Update your `pk.pbr(...)` material hex colors and add any missing colored sub-parts (buttons, stripes, lower half, accents) to match the target image!"
            )

    return {
        "passed": passed,
        "monochrome_collapse": monochrome_collapse,
        "color_coverage": coverage,
        "target_colors": target_colors,
        "render_colors": render_colors,
        "missing_colors": missing_colors,
        "code_unique_hex_count": len(code_hexes),
        "repair_instruction": repair_instruction,
    }
