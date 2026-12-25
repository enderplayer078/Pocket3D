"""Pocket3D v6.2 — Silhouette-Aligned UV Texture Baking + Mesh-Graph Harmonic Diffusion (Zero-CUDA M4).

Production-grade 1024x1024 UV texture baking onto sharp watertight Hunyuan3D-2mini-turbo geometry
in ~12-18 seconds on MacBook Air M4 CPU (zero CUDA extensions, zero VRAM spike):

  1. Halo & Ink-Free Foreground Masking (adaptive core erosion + white background fringe &
     outer 2D cartoon outline rejection + distance-transform color extrapolation -> zero white
     halos on Violin rims/chinrest and zero dark crown smears!)
  2. Calibrated PBR Albedo De-Lighting (prevents double-lighting washout under Cycles AgX &
     Three.js while preserving natural warm amber wood, rich purple, golden yellow, jet black!)
  3. Exact Orthographic 3D-to-2D Pose Alignment (Silhouette IoU + 3D Normal-Edge correlation
     + Hunyuan3D canonical +Z prior)
  4. Fast Quadric Decimation (~55K sharp faces) + Distortion-Free xatlas UV Atlas
  5. Mesh-Graph Harmonic Laplacian Diffusion (`L * C = 0` via scipy.sparse.linalg.spsolve):
     - Pins visible front vertices (`N.V >= 0.36`, Z-buffer visible) as Dirichlet boundary
     - Cleans boundary-ring specular highlights, cartoon strokes & warm-wood narrow-neck edges
       ONLY for the back diffusion boundary (never touching front projection!)
     - Solves exact discrete Laplace equation on all unseen side/back/top vertices in ~0.3s:
       * Mathematically guarantees C0/C1 seamless side continuity -> ZERO vertical equator cliff!
       * Discrete Maximum Principle -> ZERO polar bullseye rings & ZERO vertical back seam!
       * Interior front details (Master Ball 'M'/button, Violin strings/f-holes) never leak to back!
  6. Crisp 1024x1024 Z-Buffered Front UV Projection seamlessly blended into Harmonic Back +
     UV Island Margin Dilation + Matte-Satin PBR .glb Export!
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
os.environ.setdefault("U2NET_HOME", str(ROOT / "cache" / "u2net"))
os.environ.setdefault("TMPDIR", str(ROOT / "cache" / "tmp"))

import cv2  # noqa: E402
import fast_simplification  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import xatlas  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Mesh Loading, Decimation & Rotation Helpers (glTF Y-up, +Z front)
# ---------------------------------------------------------------------------
def _load_single_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            g for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0
        ]
        if not meshes:
            raise ValueError(f"No valid mesh geometry found in {path}")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f"Unsupported mesh object in {path}: {type(loaded)}")
    if len(mesh.faces) > 500:
        try:
            comps = mesh.split(only_watertight=False)
            if len(comps) > 1:
                # E13 Thin-Structure Rescue (F17 Fix):
                # Never drop structural sub-components like umbrella handles/shafts (which can be 1-10% of
                # faces when detached by a tiny marching-cubes pinch); strip ONLY micro floating dust (<0.4%)!
                total_f = len(mesh.faces)
                min_keep = max(120, int(0.004 * total_f))
                kept = [c for c in comps if len(c.faces) >= min_keep]
                if kept and len(kept) < len(comps):
                    mesh = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
        except Exception:
            pass
    mesh.remove_unreferenced_vertices()
    return mesh


def _decimate_mesh(mesh: trimesh.Trimesh, target_faces: int = 55000) -> trimesh.Trimesh:
    n_faces = len(mesh.faces)
    if n_faces <= target_faces or target_faces <= 0:
        return mesh
    ratio = float(np.clip(1.0 - (target_faces / max(n_faces, 1)), 0.05, 0.96))
    v_out, f_out = fast_simplification.simplify(
        np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
        target_reduction=ratio,
    )
    return trimesh.Trimesh(vertices=v_out, faces=f_out, process=True)


def _rot_matrix_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    ay, ax, az = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy = np.cos(ay), np.sin(ay)
    cx, sx = np.cos(ax), np.sin(ax)
    cz, sz = np.cos(az), np.sin(az)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ rx @ ry


# ---------------------------------------------------------------------------
# 2. Color Calibration (PBR De-Lighting) & Halo/Outline-Free Mask Extraction
# ---------------------------------------------------------------------------
def _calibrate_pbr_albedo(rgb_f: np.ndarray, *, gamma: float = 1.34, sat_boost: float = 1.15) -> np.ndarray:
    """Convert already-lit 2D image into natural calibrated PBR albedo without hue-shifting warm wood."""
    c = np.clip(rgb_f, 0.0, 1.0).astype(np.float32)
    c = np.power(np.clip(c, 1e-6, 1.0), gamma)
    u8 = np.clip(np.rint(c * 255.0), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)

    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    chroma_w = np.clip((sat - 16.0) / 30.0, 0.0, 1.0)
    # Extra subtle lift on high-luminance yellows (H in [18..38] in OpenCV 0..179) so gold stays bold!
    yellow_w = ((hue >= 16.0) & (hue <= 40.0) & (val > 130.0) & (sat > 24.0)).astype(np.float32)
    boost = sat_boost + 0.14 * yellow_w
    hsv[:, :, 1] = np.clip(sat * (1.0 + (boost - 1.0) * chroma_w), 0.0, 255.0)
    # Pull very dark ink/ebony tones slightly richer so black stays jet black under studio fill lights
    dark_w = np.clip((92.0 - val) / 68.0, 0.0, 1.0)
    hsv[:, :, 2] = np.clip(val * (1.0 - 0.16 * dark_w), 0.0, 255.0)
    return cv2.cvtColor(np.clip(np.rint(hsv), 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0


def _prepare_clean_image_and_mask(
    image_path: Path,
    *,
    max_dim: int = 1024,
    delight_mode: str = "off",
) -> dict[str, Any]:
    im_orig = Image.open(image_path)
    w0, h0 = im_orig.size
    if max(w0, h0) > max_dim:
        sc = max_dim / float(max(w0, h0))
        im_orig = im_orig.resize((max(64, int(round(w0 * sc))), max(64, int(round(h0 * sc)))), Image.Resampling.LANCZOS)

    has_alpha = im_orig.mode == "RGBA" and int(np.asarray(im_orig.getchannel("A")).min()) < 235
    if has_alpha:
        rgba = np.asarray(im_orig.convert("RGBA"), dtype=np.uint8)
        rgb = rgba[:, :, :3]
        alpha = rgba[:, :, 3]
        fg_raw = alpha > 170
    else:
        rgb_pil = im_orig.convert("RGB")
        rgb = np.asarray(rgb_pil, dtype=np.uint8)
        try:
            import rembg

            session = rembg.new_session("u2net")
            cut = rembg.remove(rgb_pil, session=session).convert("RGBA")
            alpha = np.asarray(cut, dtype=np.uint8)[:, :, 3]
            fg_raw = alpha > 170
            # E13 Shadow-Proof Thin-Structure Rescue (F17 Fix): union studio dark/chromatic foreground
            # with u2net on pure-white backdrops (rescues thin umbrella shafts while rejecting soft gray floor shadows!)
            border_s = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
            bg_m = np.median(border_s, axis=0)
            if float(bg_m.mean()) > 235.0 and float(np.std(border_s)) < 14.0:
                rgb_sf = rgb.astype(np.float32)
                dist_s = np.linalg.norm(rgb_sf - bg_m[None, None, :], axis=2)
                gray_sf = 0.299 * rgb_sf[:, :, 0] + 0.587 * rgb_sf[:, :, 1] + 0.114 * rgb_sf[:, :, 2]
                chroma_sf = rgb_sf.max(axis=2) - rgb_sf.min(axis=2)
                wk = (gray_sf < 145.0) | ((chroma_sf > 20.0) & (dist_s > 30.0))
                n_wk, wk_lbl, wk_st, _ = cv2.connectedComponentsWithStats(wk.astype(np.uint8), connectivity=8)
                wk_tot = max(1, int(wk.sum()))
                for wi in range(1, n_wk):
                    cm = wk_lbl == wi
                    area_w = int(wk_st[wi, cv2.CC_STAT_AREA])
                    touches_edge = bool(cm[0, :].any() or cm[-1, :].any() or cm[:, 0].any() or cm[:, -1].any())
                    if np.any(cm & (alpha > 45)) or (area_w >= max(40, int(0.004 * wk_tot)) and not touches_edge):
                        fg_raw |= cm
        except Exception:
            border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
            bg_med = np.median(border, axis=0)
            dist = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
            fg_raw = dist > 22.0

    if int(fg_raw.sum()) < 100:
        fg_raw = np.ones(rgb.shape[:2], dtype=bool)

    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_raw.astype(np.uint8), connectivity=8)
    if num_lbl > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_lbl = 1 + int(np.argmax(areas))
        max_a = float(areas.max())
        fg_clean = np.zeros_like(fg_raw)
        for lbl_i in range(1, num_lbl):
            # Keep structural thin parts down to 0.4% of main component area (e.g. umbrella handle = 3.7%)
            if lbl_i == keep_lbl or stats[lbl_i, cv2.CC_STAT_AREA] >= max(40, int(0.004 * max_a)):
                fg_clean |= (labels == lbl_i)
        fg_raw = fg_clean

    ys, xs = np.where(fg_raw)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    fg_w = max(1, x1 - x0 + 1)
    fg_h = max(1, y1 - y0 + 1)

    bg_pts = rgb[~fg_raw]
    bg_med = np.median(bg_pts.astype(np.float32), axis=0) if len(bg_pts) > 50 else np.array([255.0, 255.0, 255.0], dtype=np.float32)
    bg_is_white = bool(bg_med.mean() > 215.0)

    # v9.5 Interior Studio-White Hole Stripper:
    # u2net (rembg) often marks open interior voids (e.g., empty bookshelf bays, chair leg gaps, handles)
    # as solid foreground, causing pure-white #FFFFFF background pixels to leak onto internal 3D panels!
    # Real shaded white 3D paint has soft curvature gradients & luminance ~195-242; true studio-white voids
    # are flat clipped ~250-255 (dist_to_bg < 14, local gradient < 7, std < 4.5).
    if bg_is_white and bg_med.mean() > 235.0:
        dist_bg_all = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
        chroma_raw = (rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32))
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx_raw = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy_raw = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
        grad_raw = np.sqrt(gx_raw * gx_raw + gy_raw * gy_raw)

        # 1. Rescue enclosed 3D shaded white parts (e.g. robot white visor / chest plate / Pokeball dome)
        #    that rembg/u2net mistakenly punched out as background, while KEEPING true flat #FFFFFF voids!
        filled_fg = binary_fill_holes(fg_raw)
        punched_holes = filled_fg & (~fg_raw)
        if int(punched_holes.sum()) >= 50:
            n_ph, ph_lbl, ph_stats, _ = cv2.connectedComponentsWithStats(punched_holes.astype(np.uint8), connectivity=4)
            for phi in range(1, n_ph):
                mh = ph_lbl == phi
                vals_h = rgb[mh].astype(np.float32)
                chr_h = float(chroma_raw[mh].mean())
                is_true_studio_void = (
                    float(vals_h.mean()) >= 251.0 and float(vals_h.std()) <= 2.4 and chr_h <= 2.2
                )
                if not is_true_studio_void:
                    fg_raw |= mh

        # 2. Strip any remaining true flat studio-white voids (e.g. open bookshelf bays: mean=253.5, std=0.76, chroma=0.43)
        cand_hole = fg_raw & (dist_bg_all < 7.5) & (chroma_raw < 4.0) & (grad_raw < 6.0) & (gray_u8 > 249.0)
        if int(cand_hole.sum()) >= 120:
            n_h, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(cand_hole.astype(np.uint8), connectivity=4)
            fg_area = max(1, int(fg_raw.sum()))
            min_hole_area = max(150, int(0.003 * fg_area))
            removed_holes = np.zeros_like(fg_raw)
            for hi in range(1, n_h):
                area_h = int(h_stats[hi, cv2.CC_STAT_AREA])
                if area_h < min_hole_area:
                    continue
                mh = h_lbl == hi
                vals_h = rgb[mh].astype(np.float32)
                chr_h = float(chroma_raw[mh].mean())
                if float(vals_h.mean()) >= 251.0 and float(vals_h.std()) <= 2.4 and chr_h <= 2.2:
                    removed_holes |= mh
            if int(removed_holes.sum()) > 0 and int((fg_raw & (~removed_holes)).sum()) > 0.12 * fg_area:
                # Also dilate interior holes by 2px to peel off white anti-aliased fringe along shelf inner rims
                hole_dil = cv2.dilate(removed_holes.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
                fg_raw = fg_raw & (~hole_dil)
                if int(fg_raw.sum()) >= 100:
                    ys, xs = np.where(fg_raw)
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    fg_w = max(1, x1 - x0 + 1)
                    fg_h = max(1, y1 - y0 + 1)

    # Aggressive halo & outer-cartoon-outline stripping for clean edge extrapolation (preserving >=2.5px thin shafts!)
    dist_inside = distance_transform_edt(fg_raw)
    erode_px = max(3.5, min(8.0, min(fg_w, fg_h) * 0.020))
    fg_core = dist_inside >= erode_px
    thin_core = (dist_inside >= 1.2) & (~fg_core)
    if bg_is_white:
        dist_to_bg = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
        near_border = dist_inside < max(11.0, erode_px * 2.2)
        white_fringe = near_border & (dist_to_bg < 58.0)
        fg_core = (fg_core | thin_core) & (~white_fringe)
    else:
        fg_core = fg_core | thin_core

    gray_f = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    outer_ring = fg_raw & (dist_inside < max(8.0, min(fg_w, fg_h) * 0.026))
    cartoon_ink = outer_ring & (gray_f < 0.25) & (hsv_raw[:, :, 1] < 65.0)
    if int((fg_core & (~cartoon_ink)).sum()) > 0.50 * int(fg_raw.sum()):
        fg_core = fg_core & (~cartoon_ink)

    if int(fg_core.sum()) < 0.25 * int(fg_raw.sum()):
        fg_core = dist_inside >= 2.0
    if int(fg_core.sum()) < 50:
        fg_core = fg_raw.copy()

    # E19 Optional 2D Studio Reference Delighting (in-distribution coherent 2D image BEFORE UV baking!)
    rgb_for_albedo = rgb
    delight_meta: dict[str, Any] = {"delight_mode": delight_mode, "used_neural": False}
    cal_gamma = 1.34
    if delight_mode in ("auto", "neural"):
        try:
            from .delight_pbr import delight_image_2d
        except ImportError:
            from delight_pbr import delight_image_2d

        rgb_for_albedo, _, delight_meta = delight_image_2d(rgb, mode=delight_mode, fg_mask=fg_raw)
        if delight_meta.get("used_neural"):
            cal_gamma = 1.14  # Neural delighted albedo already removes studio over-exposure

    rgb_cal = _calibrate_pbr_albedo(rgb_for_albedo.astype(np.float32) / 255.0, gamma=cal_gamma, sat_boost=1.15)
    _, nearest_idx = distance_transform_edt(~fg_core, return_indices=True)
    rgb_extrap = rgb_cal[nearest_idx[0], nearest_idx[1]]

    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx * gx + gy * gy) * fg_core.astype(np.float32)
    p95 = float(np.percentile(edge_mag[fg_core], 95)) if fg_core.any() else 1.0
    edge_mag = np.clip(edge_mag / max(p95, 1e-4), 0.0, 1.0)

    return {
        "rgb": rgb,
        "rgb_cal": rgb_cal,
        "rgb_extrap": rgb_extrap,
        "fg_mask": fg_raw,
        "fg_core": fg_core,
        "edge_map": edge_mag,
        "bbox": (x0, y0, x1, y1),
        "fg_w": fg_w,
        "fg_h": fg_h,
        "H": rgb.shape[0],
        "W": rgb.shape[1],
        "delight_meta": delight_meta,
    }


# ---------------------------------------------------------------------------
# 3. Fast Orthographic Pose Alignment (Silhouette IoU + 3D Normal-Edge Match)
# ---------------------------------------------------------------------------
def _make_target_search_maps(img_info: dict[str, Any], grid_size: int = 112) -> tuple[np.ndarray, np.ndarray, float]:
    x0, y0, x1, y1 = img_info["bbox"]
    fg = img_info["fg_mask"][y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    em = img_info["edge_map"][y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    h, w = fg.shape
    side = max(h, w)
    pad = int(round(side * 0.10))
    canvas_side = side + 2 * pad
    fg_sq = np.zeros((canvas_side, canvas_side), dtype=np.float32)
    em_sq = np.zeros((canvas_side, canvas_side), dtype=np.float32)
    oy = (canvas_side - h) // 2
    ox = (canvas_side - w) // 2
    fg_sq[oy : oy + h, ox : ox + w] = fg
    em_sq[oy : oy + h, ox : ox + w] = em

    fg_g = cv2.resize(fg_sq, (grid_size, grid_size), interpolation=cv2.INTER_AREA) > 0.45
    em_g = cv2.resize(em_sq, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    em_g = gaussian_filter(em_g, sigma=1.1)
    aspect = float(w) / max(float(h), 1.0)
    return fg_g, em_g, aspect


def _score_pose_fast(
    pts: np.ndarray,
    nrms: np.ndarray,
    yaw: float,
    pitch: float,
    roll: float,
    tgt_mask: np.ndarray,
    tgt_edges: np.ndarray,
    tgt_aspect: float,
    grid_size: int,
) -> tuple[float, float, float]:
    R = _rot_matrix_ypr(yaw, pitch, roll)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p = np.ascontiguousarray(pts) @ R.T
        n = np.ascontiguousarray(nrms) @ R.T

    xmin, xmax = float(p[:, 0].min()), float(p[:, 0].max())
    ymin, ymax = float(p[:, 1].min()), float(p[:, 1].max())
    pw = max(xmax - xmin, 1e-6)
    ph = max(ymax - ymin, 1e-6)
    aspect_ratio_err = abs(np.log(max(pw / ph, 1e-4) / max(tgt_aspect, 1e-4)))

    side = max(pw, ph)
    pad_scale = 1.0 / (side * 1.20)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    u = ((p[:, 0] - cx) * pad_scale + 0.5) * (grid_size - 1)
    v = (0.5 - (p[:, 1] - cy) * pad_scale) * (grid_size - 1)
    ui = np.clip(np.rint(u).astype(np.int32), 0, grid_size - 1)
    vi = np.clip(np.rint(v).astype(np.int32), 0, grid_size - 1)

    sil = np.zeros((grid_size, grid_size), dtype=np.uint8)
    sil[vi, ui] = 255
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=1)
    sil_b = sil > 127

    inter = float(np.logical_and(sil_b, tgt_mask).sum())
    union = float(np.logical_or(sil_b, tgt_mask).sum())
    iou = inter / max(union, 1.0)

    front = n[:, 2] > 0.05
    edge_corr = 0.0
    if front.sum() > 200:
        pf_u, pf_v, pf_z, pf_n = ui[front], vi[front], p[front, 2], n[front]
        order = np.argsort(pf_z)
        nmap = np.zeros((grid_size, grid_size, 3), dtype=np.float32)
        nmap[pf_v[order], pf_u[order]] = pf_n[order]
        dnx = np.linalg.norm(np.diff(nmap, axis=1, prepend=nmap[:, :1]), axis=2)
        dny = np.linalg.norm(np.diff(nmap, axis=0, prepend=nmap[:1, :]), axis=2)
        n_edge = np.sqrt(dnx * dnx + dny * dny)
        sil_inner = cv2.erode(sil, np.ones((5, 5), dtype=np.uint8), iterations=1) > 127
        n_edge *= sil_inner.astype(np.float32)
        n_edge = gaussian_filter(n_edge, sigma=1.1)
        te = tgt_edges * sil_inner.astype(np.float32)
        ne_norm = float(np.linalg.norm(n_edge))
        te_norm = float(np.linalg.norm(te))
        if ne_norm > 1e-4 and te_norm > 1e-4:
            edge_corr = float((n_edge * te).sum() / (ne_norm * te_norm))

    yaw_wrap = abs(((yaw + 180.0) % 360.0) - 180.0)
    canon_prior = 0.032 * np.exp(-0.5 * (yaw_wrap / 35.0) ** 2) * np.exp(-0.5 * (pitch / 18.0) ** 2)
    tilt_reg = 0.008 * ((pitch / 30.0) ** 2 + (roll / 15.0) ** 2)

    score = iou + 0.14 * edge_corr - 0.12 * aspect_ratio_err + canon_prior - tilt_reg
    return float(score), float(iou), float(edge_corr)


def align_mesh_camera_pose(mesh: trimesh.Trimesh, img_info: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    pts, face_idx = trimesh.sample.sample_surface(mesh, 18000, seed=42)
    pts = np.nan_to_num(np.asarray(pts, dtype=np.float64), nan=0.0)
    pts = pts - 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    nrms = np.nan_to_num(np.asarray(mesh.face_normals[face_idx], dtype=np.float64), nan=0.0)

    g_coarse = 96
    tgt_m1, tgt_e1, tgt_asp = _make_target_search_maps(img_info, grid_size=g_coarse)
    coarse_results: list[tuple[float, float, float, float, float]] = []
    for yaw in range(-180, 180, 15):
        for pitch in (-20, -10, 0, 10, 20):
            sc, iou, ec = _score_pose_fast(pts, nrms, float(yaw), float(pitch), 0.0, tgt_m1, tgt_e1, tgt_asp, g_coarse)
            coarse_results.append((sc, iou, ec, float(yaw), float(pitch)))

    coarse_results.sort(key=lambda x: x[0], reverse=True)
    seeds: list[tuple[float, float]] = []
    for _, _, _, y, p in coarse_results:
        if all(abs(((y - sy + 180) % 360) - 180) > 20 or abs(p - sp) > 12 for sy, sp in seeds):
            seeds.append((y, p))
        if len(seeds) >= 4:
            break

    g_med = 120
    tgt_m2, tgt_e2, _ = _make_target_search_maps(img_info, grid_size=g_med)
    best = (-1e9, 0.0, 0.0, 0.0, 0.0, 0.0)
    for sy, sp in seeds:
        for dy in range(-12, 13, 3):
            for dp in range(-8, 9, 4):
                for rl in (-6.0, 0.0, 6.0):
                    y = ((sy + dy + 180.0) % 360.0) - 180.0
                    p = float(np.clip(sp + dp, -35.0, 35.0))
                    sc, iou, ec = _score_pose_fast(pts, nrms, y, p, rl, tgt_m2, tgt_e2, tgt_asp, g_med)
                    if sc > best[0]:
                        best = (sc, iou, ec, y, p, rl)

    g_fine = 144
    tgt_m3, tgt_e3, _ = _make_target_search_maps(img_info, grid_size=g_fine)
    _, _, _, by, bp, br = best
    best_fine = (-1e9, 0.0, 0.0, by, bp, br)
    for dy in (-2.5, -1.25, 0.0, 1.25, 2.5):
        for dp in (-2.5, -1.25, 0.0, 1.25, 2.5):
            for dr in (-3.0, -1.5, 0.0, 1.5, 3.0):
                y = ((by + dy + 180.0) % 360.0) - 180.0
                p = float(np.clip(bp + dp, -35.0, 35.0))
                r = float(np.clip(br + dr, -15.0, 15.0))
                sc, iou, ec = _score_pose_fast(pts, nrms, y, p, r, tgt_m3, tgt_e3, tgt_asp, g_fine)
                if sc > best_fine[0]:
                    best_fine = (sc, iou, ec, y, p, r)

    return {
        "yaw_deg": round(best_fine[3], 2),
        "pitch_deg": round(best_fine[4], 2),
        "roll_deg": round(best_fine[5], 2),
        "silhouette_iou": round(best_fine[1], 4),
        "normal_edge_corr": round(best_fine[2], 4),
        "pose_score": round(best_fine[0], 4),
        "align_seconds": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Vectorized Barycentric Triangle Rasterizer (Zero-CUDA Pure NumPy)
# ---------------------------------------------------------------------------
def _rasterize_zbuffer(
    verts_cam: np.ndarray,
    faces: np.ndarray,
    res: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xmin, xmax = float(verts_cam[:, 0].min()), float(verts_cam[:, 0].max())
    ymin, ymax = float(verts_cam[:, 1].min()), float(verts_cam[:, 1].max())
    pw = max(xmax - xmin, 1e-6)
    ph = max(ymax - ymin, 1e-6)

    margin = 2.0
    span = res - 1.0 - 2.0 * margin
    px = margin + (verts_cam[:, 0] - xmin) / pw * span
    py = margin + (ymax - verts_cam[:, 1]) / ph * span
    pz = verts_cam[:, 2].astype(np.float32)

    p0 = np.stack([px[faces[:, 0]], py[faces[:, 0]]], axis=1)
    p1 = np.stack([px[faces[:, 1]], py[faces[:, 1]]], axis=1)
    p2 = np.stack([px[faces[:, 2]], py[faces[:, 2]]], axis=1)
    z0, z1, z2 = pz[faces[:, 0]], pz[faces[:, 1]], pz[faces[:, 2]]

    e01 = p1 - p0
    e02 = p2 - p0
    area = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
    valid = np.abs(area) > 1e-5
    p0, p1, p2 = p0[valid], p1[valid], p2[valid]
    z0, z1, z2 = z0[valid], z1[valid], z2[valid]
    area = area[valid]

    zbuf = np.full((res, res), -1e9, dtype=np.float32)
    bx0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, res - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, res - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, res - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, res - 1)

    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1
    counts = bw * bh

    n_tri = len(area)
    chunk_pixels = 350_000
    i = 0
    while i < n_tri:
        acc = 0
        j = i
        while j < n_tri and (acc + int(counts[j]) <= chunk_pixels or j == i):
            acc += int(counts[j])
            j += 1
        c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
        tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
        starts = np.cumsum(c_cnt) - c_cnt
        local_idx = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
        bw_rep = np.repeat(c_bw, c_cnt)
        x_pix = np.repeat(c_bx0, c_cnt) + (local_idx % bw_rep)
        y_pix = np.repeat(c_by0, c_cnt) + (local_idx // bw_rep)

        fx = x_pix.astype(np.float32) + 0.5
        fy = y_pix.astype(np.float32) + 0.5
        a_t = area[tri_ids]
        v0x, v0y = p0[tri_ids, 0], p0[tri_ids, 1]
        v1x, v1y = p1[tri_ids, 0], p1[tri_ids, 1]
        v2x, v2y = p2[tri_ids, 0], p2[tri_ids, 1]

        w0 = ((v1x - fx) * (v2y - fy) - (v1y - fy) * (v2x - fx)) / a_t
        w1 = ((v2x - fx) * (v0y - fy) - (v2y - fy) * (v0x - fx)) / a_t
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            ix, iy, ti = x_pix[inside], y_pix[inside], tri_ids[inside]
            zi = w0[inside] * z0[ti] + w1[inside] * z1[ti] + w2[inside] * z2[ti]
            np.maximum.at(zbuf, (iy, ix), zi)
        i = j

    return zbuf, np.array([xmin, ymin, xmax, ymax], dtype=np.float64), np.array([margin, span], dtype=np.float64)


def _compute_depth_jump_guard(zbuf: np.ndarray, bbox_diag: float) -> np.ndarray:
    """Detect background pixels right next to a foreground silhouette overhang (e.g. apple leaf over apple crown).

    Returns boolean mask [H, W] where True means 'safe from foreground overhang bleed'.
    """
    valid = zbuf > -1e8
    z_clean = np.where(valid, zbuf, -1e9)
    # Max nearby foreground depth in a 7x7 window (~1.3% of image width)
    z_near_max = cv2.dilate(z_clean, np.ones((7, 7), dtype=np.float32))
    jump_thresh = 0.038 * max(float(bbox_diag), 1e-4)
    in_overhang_shadow = valid & ((z_near_max - z_clean) > jump_thresh)
    return ~in_overhang_shadow


def _render_mesh_ortho_view(
    verts_world: np.ndarray,
    normals_world: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tex_rgb_f: np.ndarray,
    v_center: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
    res: int = 512,
    pad_frac: float = 0.14,
) -> tuple[Image.Image, dict[str, Any]]:
    """Fast exact-orthographic studio render of a UV-textured mesh onto pure white #FFFFFF (~0.15s pure NumPy)."""
    R_v = _rot_matrix_ypr(yaw_deg, pitch_deg, roll_deg)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        vc = np.ascontiguousarray(verts_world - v_center) @ R_v.T
        nc = np.ascontiguousarray(normals_world) @ R_v.T
    nc = nc / np.maximum(np.linalg.norm(nc, axis=1, keepdims=True), 1e-8)

    xmin, xmax = float(vc[:, 0].min()), float(vc[:, 0].max())
    ymin, ymax = float(vc[:, 1].min()), float(vc[:, 1].max())
    pw = max(xmax - xmin, 1e-6)
    ph = max(ymax - ymin, 1e-6)
    side = max(pw, ph)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    usable = float(res) * (1.0 - 2.0 * pad_frac)
    sc = usable / side

    px = (vc[:, 0] - cx) * sc + res * 0.5
    py = (cy - vc[:, 1]) * sc + res * 0.5
    pz = vc[:, 2].astype(np.float32)

    p0 = np.stack([px[faces[:, 0]], py[faces[:, 0]]], axis=1).astype(np.float32)
    p1 = np.stack([px[faces[:, 1]], py[faces[:, 1]]], axis=1).astype(np.float32)
    p2 = np.stack([px[faces[:, 2]], py[faces[:, 2]]], axis=1).astype(np.float32)
    z0, z1, z2 = pz[faces[:, 0]], pz[faces[:, 1]], pz[faces[:, 2]]

    e01 = p1 - p0
    e02 = p2 - p0
    area = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
    valid = np.abs(area) > 1e-5
    fv = faces[valid]
    p0, p1, p2 = p0[valid], p1[valid], p2[valid]
    z0, z1, z2 = z0[valid], z1[valid], z2[valid]
    area = area[valid]

    zbuf = np.full((res, res), -1e9, dtype=np.float32)
    img_buf = np.ones((res, res, 3), dtype=np.float32)  # pure white studio background
    mask_buf = np.zeros((res, res), dtype=bool)

    bx0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, res - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, res - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, res - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, res - 1)
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1
    counts = bw * bh

    # Soft studio key + fill light in camera frame so img2img sees crisp 3D volume
    l_key = np.array([0.28, 0.42, 0.86], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill = np.array([-0.45, -0.15, 0.88], dtype=np.float32)
    l_fill /= np.linalg.norm(l_fill)
    H_t, W_t = tex_rgb_f.shape[:2]

    n_tri = len(area)
    chunk_pixels = 350_000
    i = 0
    while i < n_tri:
        acc = 0
        j = i
        while j < n_tri and (acc + int(counts[j]) <= chunk_pixels or j == i):
            acc += int(counts[j])
            j += 1
        c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
        tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
        starts = np.cumsum(c_cnt) - c_cnt
        local_idx = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
        bw_rep = np.repeat(c_bw, c_cnt)
        x_pix = np.repeat(c_bx0, c_cnt) + (local_idx % bw_rep)
        y_pix = np.repeat(c_by0, c_cnt) + (local_idx // bw_rep)

        fx = x_pix.astype(np.float32) + 0.5
        fy = y_pix.astype(np.float32) + 0.5
        a_t = area[tri_ids]
        v0x, v0y = p0[tri_ids, 0], p0[tri_ids, 1]
        v1x, v1y = p1[tri_ids, 0], p1[tri_ids, 1]
        v2x, v2y = p2[tri_ids, 0], p2[tri_ids, 1]

        w0 = ((v1x - fx) * (v2y - fy) - (v1y - fy) * (v2x - fx)) / a_t
        w1 = ((v2x - fx) * (v0y - fy) - (v2y - fy) * (v0x - fx)) / a_t
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            ix, iy, ti = x_pix[inside], y_pix[inside], tri_ids[inside]
            b0 = np.clip(w0[inside], 0.0, 1.0)
            b1 = np.clip(w1[inside], 0.0, 1.0)
            b2 = np.clip(w2[inside], 0.0, 1.0)
            zi = b0 * z0[ti] + b1 * z1[ti] + b2 * z2[ti]
            # Sort back-to-front so painter's overwrite is exact per pixel
            ord_z = np.argsort(zi)
            ix, iy, ti, zi = ix[ord_z], iy[ord_z], ti[ord_z], zi[ord_z]
            b0, b1, b2 = b0[ord_z], b1[ord_z], b2[ord_z]
            closer = zi >= zbuf[iy, ix]
            if np.any(closer):
                ix, iy, ti, zi = ix[closer], iy[closer], ti[closer], zi[closer]
                b0, b1, b2 = b0[closer][:, None], b1[closer][:, None], b2[closer][:, None]
                f0, f1, f2 = fv[ti, 0], fv[ti, 1], fv[ti, 2]
                uv_p = b0 * uvs[f0] + b1 * uvs[f1] + b2 * uvs[f2]
                tx = np.clip((uv_p[:, 0] * (W_t - 1)).astype(np.int32), 0, W_t - 1)
                ty = np.clip(((1.0 - uv_p[:, 1]) * (H_t - 1)).astype(np.int32), 0, H_t - 1)
                albedo = tex_rgb_f[ty, tx]
                n_p = b0 * nc[f0] + b1 * nc[f1] + b2 * nc[f2]
                n_p = n_p / np.maximum(np.linalg.norm(n_p, axis=1, keepdims=True), 1e-6)
                nd1 = np.maximum(0.0, n_p[:, 0] * l_key[0] + n_p[:, 1] * l_key[1] + n_p[:, 2] * l_key[2])
                nd2 = np.maximum(0.0, n_p[:, 0] * l_fill[0] + n_p[:, 1] * l_fill[1] + n_p[:, 2] * l_fill[2])
                shade = (0.48 + 0.44 * nd1 + 0.14 * nd2)[:, None]
                col = np.clip(np.power(np.clip(albedo, 1e-6, 1.0), 1.0 / 1.25) * shade, 0.0, 1.0)
                zbuf[iy, ix] = zi
                img_buf[iy, ix] = col
                mask_buf[iy, ix] = True
        i = j

    im_u8 = np.clip(np.rint(img_buf * 255.0), 0, 255).astype(np.uint8)
    meta = {
        "yaw_deg": float(yaw_deg),
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "res": int(res),
        "cx": float(cx),
        "cy": float(cy),
        "sc": float(sc),
        "bbox_diag": float(np.sqrt(pw * pw + ph * ph + float(vc[:, 2].max() - vc[:, 2].min()) ** 2)),
    }
    return Image.fromarray(im_u8, mode="RGB"), meta


def _harmonize_view_to_front_lab(
    view_rgb_cal: np.ndarray,
    view_fg: np.ndarray,
    front_rgb_cal: np.ndarray,
    front_fg: np.ndarray,
) -> np.ndarray:
    """Gently match extra-view CIELAB mean brightness/chroma toward Front view so seams stay invisible."""
    if int(view_fg.sum()) < 100 or int(front_fg.sum()) < 100:
        return view_rgb_cal
    v_u8 = np.clip(np.rint(view_rgb_cal * 255.0), 0, 255).astype(np.uint8)
    f_u8 = np.clip(np.rint(front_rgb_cal * 255.0), 0, 255).astype(np.uint8)
    v_lab = cv2.cvtColor(v_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    f_lab = cv2.cvtColor(f_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    v_med = np.median(v_lab[view_fg], axis=0)
    f_med = np.median(f_lab[front_fg], axis=0)
    # Gentle 45% L-shift and 25% a/b-shift preserves distinct back colors while eliminating exposure jumps
    delta = np.array([
        np.clip((f_med[0] - v_med[0]) * 0.45, -18.0, 18.0),
        np.clip((f_med[1] - v_med[1]) * 0.25, -10.0, 10.0),
        np.clip((f_med[2] - v_med[2]) * 0.25, -10.0, 10.0),
    ], dtype=np.float32)
    v_lab[:, :, 0] = np.clip(v_lab[:, :, 0] + delta[0], 0.0, 255.0)
    v_lab[:, :, 1] = np.clip(v_lab[:, :, 1] + delta[1], 0.0, 255.0)
    v_lab[:, :, 2] = np.clip(v_lab[:, :, 2] + delta[2], 0.0, 255.0)
    out_u8 = cv2.cvtColor(np.clip(np.rint(v_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_u8.astype(np.float32) / 255.0


def _rasterize_uv_gbuffer_with_harmonic(
    uvs: np.ndarray,
    faces: np.ndarray,
    verts_cam: np.ndarray,
    normals_cam: np.ndarray,
    harmonic_vrgb: np.ndarray,
    tex_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize UV atlas into [tex_size, tex_size] G-buffer (cam pos, cam normal, harmonic RGB, valid mask)."""
    ux = uvs[:, 0] * (tex_size - 1.0)
    uy = (1.0 - uvs[:, 1]) * (tex_size - 1.0)

    p0 = np.stack([ux[faces[:, 0]], uy[faces[:, 0]]], axis=1).astype(np.float32)
    p1 = np.stack([ux[faces[:, 1]], uy[faces[:, 1]]], axis=1).astype(np.float32)
    p2 = np.stack([ux[faces[:, 2]], uy[faces[:, 2]]], axis=1).astype(np.float32)

    e01 = p1 - p0
    e02 = p2 - p0
    area = e01[:, 0] * e02[:, 1] - e01[:, 1] * e02[:, 0]
    valid = np.abs(area) > 1e-6
    f_v = faces[valid]
    p0, p1, p2 = p0[valid], p1[valid], p2[valid]
    area = area[valid]

    pos_cam_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_cam_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    harm_rgb_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_mask = np.zeros((tex_size, tex_size), dtype=bool)

    bx0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, tex_size - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, tex_size - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, tex_size - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, tex_size - 1)

    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1
    counts = bw * bh

    vc_f = verts_cam.astype(np.float32)
    nc_f = normals_cam.astype(np.float32)
    hr_f = harmonic_vrgb.astype(np.float32)

    n_tri = len(area)
    chunk_pixels = 450_000
    i = 0
    while i < n_tri:
        acc = 0
        j = i
        while j < n_tri and (acc + int(counts[j]) <= chunk_pixels or j == i):
            acc += int(counts[j])
            j += 1
        c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
        tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
        starts = np.cumsum(c_cnt) - c_cnt
        local_idx = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
        bw_rep = np.repeat(c_bw, c_cnt)
        x_pix = np.repeat(c_bx0, c_cnt) + (local_idx % bw_rep)
        y_pix = np.repeat(c_by0, c_cnt) + (local_idx // bw_rep)

        fx = x_pix.astype(np.float32) + 0.5
        fy = y_pix.astype(np.float32) + 0.5
        a_t = area[tri_ids]
        v0x, v0y = p0[tri_ids, 0], p0[tri_ids, 1]
        v1x, v1y = p1[tri_ids, 0], p1[tri_ids, 1]
        v2x, v2y = p2[tri_ids, 0], p2[tri_ids, 1]

        w0 = ((v1x - fx) * (v2y - fy) - (v1y - fy) * (v2x - fx)) / a_t
        w1 = ((v2x - fx) * (v0y - fy) - (v2y - fy) * (v0x - fx)) / a_t
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -0.015) & (w1 >= -0.015) & (w2 >= -0.015)
        if np.any(inside):
            ix, iy, ti = x_pix[inside], y_pix[inside], tri_ids[inside]
            b0 = np.clip(w0[inside], 0.0, 1.0)[:, None]
            b1 = np.clip(w1[inside], 0.0, 1.0)[:, None]
            b2 = np.clip(w2[inside], 0.0, 1.0)[:, None]
            bsum = np.maximum(b0 + b1 + b2, 1e-6)
            b0, b1, b2 = b0 / bsum, b1 / bsum, b2 / bsum

            f0, f1, f2 = f_v[ti, 0], f_v[ti, 1], f_v[ti, 2]
            pos_cam_buf[iy, ix] = b0 * vc_f[f0] + b1 * vc_f[f1] + b2 * vc_f[f2]
            n_interp = b0 * nc_f[f0] + b1 * nc_f[f1] + b2 * nc_f[f2]
            n_len = np.maximum(np.linalg.norm(n_interp, axis=1, keepdims=True), 1e-6)
            nrm_cam_buf[iy, ix] = n_interp / n_len
            harm_rgb_buf[iy, ix] = b0 * hr_f[f0] + b1 * hr_f[f1] + b2 * hr_f[f2]
            valid_mask[iy, ix] = True
        i = j

    return pos_cam_buf, nrm_cam_buf, harm_rgb_buf, valid_mask


def _bilinear_sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H_a, W_a = arr.shape[0], arr.shape[1]
    xc = np.clip(xs, 0.0, float(W_a - 1))
    yc = np.clip(ys, 0.0, float(H_a - 1))
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    x1 = np.minimum(x0 + 1, W_a - 1)
    y1 = np.minimum(y0 + 1, H_a - 1)
    wx = (xc - x0).astype(np.float32)
    wy = (yc - y0).astype(np.float32)
    if arr.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    return (
        arr[y0, x0] * ((1.0 - wx) * (1.0 - wy))
        + arr[y0, x1] * (wx * (1.0 - wy))
        + arr[y1, x0] * ((1.0 - wx) * wy)
        + arr[y1, x1] * (wx * wy)
    )


def _rgb_sat_val(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    sat = np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0.0)
    return sat, mx


def _dominant_mode_color(rgb_pts: np.ndarray, bins: int = 8) -> np.ndarray:
    if len(rgb_pts) < 20:
        return np.median(rgb_pts, axis=0).astype(np.float32)
    q = np.clip((rgb_pts * bins).astype(np.int32), 0, bins - 1)
    keys = q[:, 0] * (bins * bins) + q[:, 1] * bins + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = uniq[int(np.argmax(counts))]
    bk_r, bk_g, bk_b = best_key // (bins * bins), (best_key // bins) % bins, best_key % bins
    near = (np.abs(q[:, 0] - bk_r) <= 1) & (np.abs(q[:, 1] - bk_g) <= 1) & (np.abs(q[:, 2] - bk_b) <= 1)
    return np.median(rgb_pts[near], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Sparse Mesh-Graph Harmonic Laplacian Diffusion (L * C = 0)
# ---------------------------------------------------------------------------
def _solve_harmonic_back_colors(
    mesh: trimesh.Trimesh,
    verts_cam: np.ndarray,
    normals_cam: np.ndarray,
    zbuf_max: np.ndarray,
    cam_bbox: np.ndarray,
    z_params: np.ndarray,
    z_tol: float,
    img_info: dict[str, Any],
) -> np.ndarray:
    """Solve sparse graph Laplacian L*C = 0 on unseen vertices from visible front boundary.

    Guarantees mathematically:
      - C0/C1 continuity right across the side equator seam (ZERO vertical cliff!)
      - Discrete Maximum Principle on the back & top poles (ZERO bullseye rings & ZERO vertical seam!)
      - Clean warm-wood neck/shoulder boundary on wooden instruments (ONLY applied to back fill!)
    """
    n_v = len(mesh.vertices)
    xmin, ymin, xmax, ymax = [float(x) for x in cam_bbox]
    pw = max(xmax - xmin, 1e-6)
    ph = max(ymax - ymin, 1e-6)
    z_margin, z_span = float(z_params[0]), float(z_params[1])
    zres = zbuf_max.shape[0]

    u_rel = np.clip((verts_cam[:, 0] - xmin) / pw, 0.0, 1.0)
    v_rel = np.clip((ymax - verts_cam[:, 1]) / ph, 0.0, 1.0)
    y_cam = 1.0 - v_rel

    zx = np.clip(np.rint(z_margin + u_rel * z_span).astype(np.int32), 0, zres - 1)
    zy = np.clip(np.rint(z_margin + v_rel * z_span).astype(np.int32), 0, zres - 1)
    is_vis = verts_cam[:, 2] >= (zbuf_max[zy, zx] - z_tol)
    bbox_diag_local = float(np.sqrt(pw * pw + ph * ph + float(verts_cam[:, 2].max() - verts_cam[:, 2].min()) ** 2))
    safe_depth = _compute_depth_jump_guard(zbuf_max, bbox_diag_local)[zy, zx]

    ix0, iy0, ix1, iy1 = img_info["bbox"]
    fg_w = max(1.0, float(ix1 - ix0))
    fg_h = max(1.0, float(iy1 - iy0))
    img_x = (ix0 + u_rel * fg_w).astype(np.float32)
    img_y = (iy0 + v_rel * fg_h).astype(np.float32)

    v_rgb = _bilinear_sample(img_info["rgb_extrap"], img_x, img_y).astype(np.float32)
    v_fg = _bilinear_sample(img_info["fg_mask"].astype(np.float32), img_x, img_y)
    cos_t = normals_cam[:, 2]

    # Known Dirichlet vertices: front-facing, unoccluded, inside foreground, and NOT in a foreground-overhang bleed zone!
    known = (cos_t >= 0.34) & is_vis & safe_depth & (v_fg >= 0.65)
    if int(known.sum()) < 50:
        known = (cos_t >= 0.34) & is_vis & (v_fg >= 0.55)
    if int(known.sum()) < 50:
        known = (cos_t >= 0.15) & is_vis

    # Clean ONLY the thin Dirichlet boundary zone (not the crisp center front) of specular blowouts
    # & narrow ebony-over-wood neck edges so harmonic diffusion carries pure clean material colors!
    sat_v, val_v = _rgb_sat_val(v_rgb)
    upper_known = known & (y_cam > 0.54)
    upper_non_white = upper_known & ~((val_v > 0.76) & (sat_v < 0.18))
    upper_is_colored = bool(int(upper_non_white.sum()) > 0.52 * max(1, int(upper_known.sum())))

    # Detect warm wooden body (like Violin) + narrow upper shaft (neck/shoulder transition)
    n_sl = 32
    sl_idx = np.clip((y_cam * (n_sl - 1)).astype(np.int32), 0, n_sl - 1)
    sl_w = np.zeros(n_sl, dtype=np.float32)
    for bi in range(n_sl):
        mb = known & (sl_idx == bi)
        if int(mb.sum()) >= 10:
            sl_w[bi] = float(np.percentile(u_rel[mb], 95) - np.percentile(u_rel[mb], 5))
    max_w = max(float(sl_w.max()), 1e-4)

    wide_wood = known & (sl_w[sl_idx] >= 0.55 * max_w) & (sat_v > 0.25) & (val_v > 0.14) & (val_v < 0.84)
    body_dom = _dominant_mode_color(v_rgb[wide_wood], bins=8) if int(wide_wood.sum()) >= 150 else None
    is_warm_wood = bool(
        body_dom is not None
        and (body_dom[0] > body_dom[1] * 1.18)
        and (body_dom[1] > body_dom[2] * 1.15)
        and (float(body_dom[0]) > 0.22)
    )

    bc_rgb = v_rgb.copy()

    # 1. Strip blown-out 2D white specular glare on top-dome boundary (y > 0.72) ONLY when upper dome is colored/dark
    if upper_is_colored:
        dome_clean = upper_known & (y_cam >= 0.58) & (y_cam <= 0.85) & ~((val_v > 0.74) & (sat_v < 0.20))
        if int(dome_clean.sum()) >= 100:
            dome_col = _dominant_mode_color(v_rgb[dome_clean], bins=8)
            glare_bc = known & (cos_t < 0.62) & (y_cam > 0.72) & (val_v > 0.74) & (sat_v < 0.20)
            bc_rgb[glare_bc] = dome_col
            # Also exclude glare-bleached vertices from Dirichlet pins near the top pole so clean purple/charcoal diffuses smoothly!
            known = known & ~(glare_bc & (cos_t < 0.52))

    # 2. On warm wooden instruments (Violin): replace dark low-chroma ebony fingerboard pixels on the
    #    outer/side boundary of the neck & upper shoulder (NEVER on front N.V > 0.55!) with smooth maple/varnish wood!
    if is_warm_wood and body_dom is not None:
        maple = np.clip(body_dom * np.array([1.06, 1.10, 1.12], dtype=np.float32), 0.0, 0.86)
        narrow_or_shoulder = (sl_w[sl_idx] < 0.52 * max_w) & (y_cam > 0.44)
        dark_ebony_edge = known & narrow_or_shoulder & (cos_t < 0.68) & (sat_v < 0.24) & (val_v < 0.48)
        bc_rgb[dark_ebony_edge] = maple

    # 3. Build strongly anisotropic horizontal-conductance mesh graph Laplacian with smooth polar isotropy:
    #    - Along mid-latitudes/equator: horizontal edges conduct ~24x stronger than vertical edges ->
    #      equators & upper/lower color zones wrap cleanly 360 deg around SIDE and BACK without dissolving!
    #    - Near top/bottom poles (|y_rel| > 0.72): smoothly relaxes to isotropic -> ZERO polar bullseyes!
    edges = np.asarray(mesh.edges_unique, dtype=np.int32)
    if len(edges) == 0:
        return bc_rgb
    u_e, v_e = edges[:, 0], edges[:, 1]
    diff_cam = verts_cam[u_e] - verts_cam[v_e]
    dist_e = np.linalg.norm(diff_cam, axis=1)
    sin_slope = np.abs(diff_cam[:, 1]) / np.maximum(dist_e, 1e-6)  # 0=horizontal, 1=vertical

    # Polar isotropy ramp: 1.0 in equatorial/mid body (|y-0.5| < 0.30), fades smoothly to 0.0 near poles (|y-0.5| >= 0.44)
    y_edge = 0.5 * (y_cam[u_e] + y_cam[v_e])
    pole_dist = np.abs(y_edge - 0.5) * 2.0  # 0 at equator, 1 at top/bottom pole
    t_iso = np.clip((0.88 - pole_dist) / (0.88 - 0.58), 0.0, 1.0)
    aniso_strength = t_iso * t_iso * (3.0 - 2.0 * t_iso)  # 1.0 mid-body, 0.0 poles

    # Directional conductance: horizontal edges get weight ~1.0, vertical edges attenuated down to ~0.04 in mid-body!
    vert_atten = 1.0 - 0.96 * aniso_strength * (sin_slope ** 1.6)
    w_e = (vert_atten / np.maximum(dist_e, 1e-4)).astype(np.float64)
    w_e = np.clip(w_e, 1e-3, 1e4)

    rows = np.concatenate([u_e, v_e])
    cols = np.concatenate([v_e, u_e])
    vals = np.concatenate([w_e, w_e])
    W = sparse.coo_matrix((vals, (rows, cols)), shape=(n_v, n_v)).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sparse.diags(deg + 1e-8) - W

    unknown_idx = np.where(~known)[0]
    known_idx = np.where(known)[0]
    if len(unknown_idx) == 0 or len(known_idx) == 0:
        return bc_rgb

    # Single light anisotropic boundary smooth (removes 1px ink noise WITHOUT blurring sharp horizontal equators!)
    is_boundary = np.zeros(n_v, dtype=bool)
    is_boundary[u_e[known[u_e] & (~known[v_e])]] = True
    is_boundary[v_e[known[v_e] & (~known[u_e])]] = True
    if is_boundary.any():
        W_norm = sparse.diags(1.0 / np.maximum(deg, 1e-8)) @ W
        nb_avg = W_norm @ bc_rgb
        bc_rgb[is_boundary] = 0.65 * bc_rgb[is_boundary] + 0.35 * nb_avg[is_boundary]

    # 4. Screened Poisson Elevation Anchor: (L + diag(lam)) * C_U = -L_UK * C_K + lam * C_seam(y_cam)
    #    - C_seam(y) is sampled STRICTLY from the exact Dirichlet boundary vertices (bc_rgb[is_boundary])
    #      so it matches the side seam 1:1 -> MATHEMATICALLY ZERO vertical equator cliff!
    #    - lam(p) smoothly ramps from 0 at seam -> 0.045*deg in deep mid-band -> 0 at poles (|y-0.5|>0.37)
    #      so equators & upper/lower hemispheres wrap crisply 360 deg around BACK with ZERO polar bullseyes!
    n_sb = 64
    seam_palette = np.zeros((n_sb, 3), dtype=np.float64)
    seam_has = np.zeros(n_sb, dtype=bool)
    b_verts = np.where(is_boundary)[0] if is_boundary.any() else known_idx
    by_idx = np.clip((y_cam[b_verts] * (n_sb - 1)).astype(np.int32), 0, n_sb - 1)
    for bi in range(n_sb):
        mb = by_idx == bi
        if int(mb.sum()) >= 3:
            seam_palette[bi] = np.median(bc_rgb[b_verts[mb]], axis=0)
            seam_has[bi] = True
    if seam_has.any():
        v_bins = np.where(seam_has)[0]
        for bi in range(n_sb):
            if not seam_has[bi]:
                seam_palette[bi] = seam_palette[v_bins[int(np.argmin(np.abs(v_bins - bi)))]]
    else:
        seam_palette[:] = np.median(bc_rgb[known_idx], axis=0)

    # Interpolate C_seam at each unknown vertex's exact camera-leveled y_cam
    yu = y_cam[unknown_idx] * (n_sb - 1)
    yu0 = np.clip(np.floor(yu).astype(np.int32), 0, n_sb - 1)
    yu1 = np.clip(yu0 + 1, 0, n_sb - 1)
    yuf = (yu - yu0)[:, None]
    c_seam_u = (1.0 - yuf) * seam_palette[yu0] + yuf * seam_palette[yu1]

    # Smooth screening weight lam: 0 at seam (cos >= 0.28), rises smoothly across side/back, 0 at poles!
    # Also set lam = 0 on narrow warm-wood upper shafts (e.g. Violin neck) so they keep pure v6.3 harmonic wood!
    u_pole = np.abs(y_cam[unknown_idx] - 0.5) * 2.0  # 0 equator, 1 pole
    tp = np.clip((0.82 - u_pole) / (0.82 - 0.56), 0.0, 1.0)
    pole_fade = tp * tp * (3.0 - 2.0 * tp)
    tb = np.clip((0.26 - cos_t[unknown_idx]) / (0.26 - (-0.25)), 0.0, 1.0)
    back_fade = tb * tb * (3.0 - 2.0 * tb)
    neck_mask = (
        (sl_w[sl_idx[unknown_idx]] < 0.52 * max_w) & (y_cam[unknown_idx] > 0.44)
        if is_warm_wood
        else np.zeros(len(unknown_idx), dtype=bool)
    )
    lam_u = np.where(neck_mask, 0.0, 0.055 * deg[unknown_idx] * pole_fade * back_fade)

    # Solve Screened Poisson: (L_UU + diag(lam_u)) * C_U = -L_UK * C_K + lam_u * C_seam_U
    L_uu = (L[unknown_idx][:, unknown_idx] + sparse.diags(lam_u)).tocsc()
    L_uk = L[unknown_idx][:, known_idx].tocsc()
    rhs = -(L_uk @ bc_rgb[known_idx].astype(np.float64)) + (lam_u[:, None] * c_seam_u)
    sol = spsolve(L_uu, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]

    out_rgb = bc_rgb.copy()
    out_rgb[unknown_idx] = np.clip(sol, 0.0, 1.0).astype(np.float32)
    return out_rgb


# ---------------------------------------------------------------------------
# 6. Main Pipeline: Silhouette-Aligned UV + Harmonic Back -> PBR .glb
# ---------------------------------------------------------------------------
def bake_aligned_uv_texture(
    mesh_glb: Path,
    image_path: Path,
    out_glb: Path,
    *,
    tex_size: int = 1024,
    target_faces: int = 55000,
    rotate_front_to_plus_z: bool = True,
    save_texture_png: Path | None = None,
    render_views_dir: Path | None = None,
    extra_views: list[dict[str, Any]] | None = None,
    uv_cache_path: Path | None = None,
    delight_mode: str = "off",
) -> dict[str, Any]:
    """Bake a crisp silhouette-aligned UV texture with Leak-Proof Mask, Overlap-Harmonized Multi-View Fusion & Pass-1 Cache."""
    t0 = time.monotonic()
    img_info = _prepare_clean_image_and_mask(image_path, max_dim=max(1024, tex_size), delight_mode=delight_mode)

    used_uv_cache = False
    if uv_cache_path is not None and uv_cache_path.is_file() and extra_views:
        # E18 Zero-Loss Speedup: reuse exact Pass-1 decimated mesh, pose alignment, harmonic back & xatlas UVs (~15-20s saved!)
        c_data = np.load(str(uv_cache_path), allow_pickle=False)
        raw_faces = int(c_data["raw_faces"])
        v_welded = c_data["v_welded"]
        vn_welded = c_data["vn_welded"]
        faces_welded = c_data["faces_welded"]
        v_center = c_data["v_center"]
        R_cam = c_data["R_cam"]
        verts_cam_w = c_data["verts_cam_w"]
        normals_cam_w = c_data["normals_cam_w"]
        zbuf_max = c_data["zbuf_max"]
        cam_bbox = c_data["cam_bbox"]
        z_params = c_data["z_params"]
        z_tol = float(c_data["z_tol"])
        bbox_diag = float(c_data["bbox_diag"])
        harmonic_welded_rgb = c_data["harmonic_welded_rgb"]
        vmapping = c_data["vmapping"]
        faces_uv = c_data["faces_uv"]
        uvs_f = c_data["uvs_f"]
        pose = json.loads(str(c_data["pose_json"]))
        mesh = trimesh.Trimesh(vertices=v_welded, faces=faces_welded, process=False)
        dec_s, harm_s, uv_s = 0.0, 0.0, 0.0
        zres = int(zbuf_max.shape[0])
        xmin, ymin, xmax, ymax = [float(x) for x in cam_bbox]
        pw, ph = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
        used_uv_cache = True
    else:
        mesh_raw = _load_single_trimesh(mesh_glb)
        raw_faces = len(mesh_raw.faces)

        # 2. Quadric decimation (~55K sharp faces)
        t_dec = time.monotonic()
        mesh = _decimate_mesh(mesh_raw, target_faces=target_faces)
        dec_s = round(time.monotonic() - t_dec, 2)

        # 3. Exact orthographic camera pose alignment
        pose = align_mesh_camera_pose(mesh, img_info)
        yaw_deg = float(pose["yaw_deg"])
        pitch_deg = float(pose["pitch_deg"])
        roll_deg = float(pose["roll_deg"])

        if rotate_front_to_plus_z and abs(yaw_deg) > 1.0:
            rot_y_mat = np.eye(4, dtype=np.float64)
            rot_y_mat[:3, :3] = _rot_matrix_ypr(yaw_deg, 0.0, 0.0)
            mesh.apply_transform(rot_y_mat)
            b = mesh.bounds
            cxz = 0.5 * (b[0] + b[1])
            mesh.apply_translation([-cxz[0], -b[0][1], -cxz[2]])
            R_cam = _rot_matrix_ypr(0.0, pitch_deg, roll_deg)
        else:
            R_cam = _rot_matrix_ypr(yaw_deg, pitch_deg, roll_deg)

        # Compute camera-frame vertices & normals on welded mesh BEFORE UV split (so Laplacian graph is 100% connected!)
        v_welded = np.asarray(mesh.vertices, dtype=np.float64)
        v_center = 0.5 * (v_welded.min(axis=0) + v_welded.max(axis=0))
        vn_welded = np.nan_to_num(np.asarray(mesh.vertex_normals, dtype=np.float64), nan=0.0)
        vn_len = np.linalg.norm(vn_welded, axis=1, keepdims=True)
        vn_welded = np.where(vn_len > 1e-8, vn_welded / np.maximum(vn_len, 1e-8), np.array([[0.0, 0.0, 1.0]]))

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            verts_cam_w = np.ascontiguousarray(v_welded - v_center) @ R_cam.T
            normals_cam_w = np.ascontiguousarray(vn_welded) @ R_cam.T
        normals_cam_w = normals_cam_w / np.maximum(np.linalg.norm(normals_cam_w, axis=1, keepdims=True), 1e-8)

        # 4. Rasterize Camera-Space Z-Buffer (512x512) & Solve Harmonic Laplacian Diffusion on Welded Mesh!
        t_harm = time.monotonic()
        zres = 512
        faces_welded = np.asarray(mesh.faces, dtype=np.int32)
        zbuf, cam_bbox, z_params = _rasterize_zbuffer(verts_cam_w, faces_welded, res=zres)
        zbuf_max = cv2.dilate(zbuf, np.ones((3, 3), dtype=np.float32))
        xmin, ymin, xmax, ymax = [float(x) for x in cam_bbox]
        pw = max(xmax - xmin, 1e-6)
        ph = max(ymax - ymin, 1e-6)
        bbox_diag = float(np.sqrt(pw * pw + ph * ph + (float(verts_cam_w[:, 2].max() - verts_cam_w[:, 2].min())) ** 2))
        z_tol = 0.022 * max(bbox_diag, 1e-4)

        harmonic_welded_rgb = _solve_harmonic_back_colors(
            mesh, verts_cam_w, normals_cam_w, zbuf_max, cam_bbox, z_params, z_tol, img_info
        )
        harm_s = round(time.monotonic() - t_harm, 2)

        # 5. Distortion-free xatlas UV parameterization (maps welded attributes onto UV-split vertices via vmapping!)
        t_uv = time.monotonic()
        vmapping, indices, uvs = xatlas.parametrize(
            np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            np.ascontiguousarray(mesh.faces, dtype=np.int32),
        )
        uv_s = round(time.monotonic() - t_uv, 2)
        faces_uv = np.asarray(indices, dtype=np.int32)
        uvs_f = np.asarray(uvs, dtype=np.float32)

        if uv_cache_path is not None and not extra_views:
            uv_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                str(uv_cache_path),
                raw_faces=np.int32(raw_faces),
                v_welded=v_welded,
                vn_welded=vn_welded,
                faces_welded=faces_welded,
                v_center=v_center,
                R_cam=R_cam,
                verts_cam_w=verts_cam_w,
                normals_cam_w=normals_cam_w,
                zbuf_max=zbuf_max,
                cam_bbox=cam_bbox,
                z_params=z_params,
                z_tol=np.float64(z_tol),
                bbox_diag=np.float64(bbox_diag),
                harmonic_welded_rgb=harmonic_welded_rgb,
                vmapping=np.asarray(vmapping, dtype=np.int32),
                faces_uv=faces_uv,
                uvs_f=uvs_f,
                pose_json=np.array(json.dumps(pose)),
            )

    verts_uv = v_welded[vmapping]
    verts_cam = verts_cam_w[vmapping]
    normals_cam = normals_cam_w[vmapping]
    harmonic_uv_rgb = harmonic_welded_rgb[vmapping]
    uv_mesh = trimesh.Trimesh(vertices=verts_uv, faces=faces_uv, process=False)

    # 6. Rasterize 1024x1024 UV G-Buffer & Blend Razor-Sharp 2D Front with Seamless Harmonic Back!
    t_bake = time.monotonic()
    pos_cam_buf, nrm_cam_buf, harm_rgb_buf, valid_mask = _rasterize_uv_gbuffer_with_harmonic(
        uvs_f, faces_uv, verts_cam, normals_cam, harmonic_uv_rgb, tex_size=tex_size
    )

    z_margin, z_span = float(z_params[0]), float(z_params[1])
    vy, vx = np.where(valid_mask)
    pc = pos_cam_buf[vy, vx]
    nc = nrm_cam_buf[vy, vx]
    back_harm = harm_rgb_buf[vy, vx]

    u_rel = np.clip((pc[:, 0] - xmin) / pw, 0.0, 1.0)
    v_rel = np.clip((ymax - pc[:, 1]) / ph, 0.0, 1.0)

    zx = np.clip(np.rint(z_margin + u_rel * z_span).astype(np.int32), 0, zres - 1)
    zy = np.clip(np.rint(z_margin + v_rel * z_span).astype(np.int32), 0, zres - 1)
    is_visible = pc[:, 2] >= (zbuf_max[zy, zx] - z_tol)
    safe_depth_tex = _compute_depth_jump_guard(zbuf_max, bbox_diag)[zy, zx]

    ix0, iy0, ix1, iy1 = img_info["bbox"]
    fg_w = max(1.0, float(ix1 - ix0))
    fg_h = max(1.0, float(iy1 - iy0))
    img_x = (ix0 + u_rel * fg_w).astype(np.float32)
    img_y = (iy0 + v_rel * fg_h).astype(np.float32)

    front_rgb = _bilinear_sample(img_info["rgb_extrap"], img_x, img_y)
    in_fg = _bilinear_sample(img_info["fg_mask"].astype(np.float32), img_x, img_y)

    # Smoothstep front normal gate centered right on the harmonic Dirichlet boundary (0.34 -> 0.52):
    # guarantees invisible C0/C1 blend from crisp 1024px front into harmonic side/back!
    cos_theta = nc[:, 2]
    t_nv = np.clip((cos_theta - 0.30) / (0.52 - 0.30), 0.0, 1.0)
    smooth_nv = t_nv * t_nv * (3.0 - 2.0 * t_nv)
    # Depth-jump guard suppresses leaf/handle overhang bleed onto background surfaces behind them!
    overhang_factor = np.where(safe_depth_tex, 1.0, 0.08).astype(np.float32)
    w_front = smooth_nv * is_visible.astype(np.float32) * overhang_factor * np.clip((in_fg - 0.25) / 0.55, 0.0, 1.0)

    # Gently replace glaring white top-pole 2D specular spot with smooth harmonic dome color on colored domes
    sat_f, val_f = _rgb_sat_val(front_rgb)
    y_cam = 1.0 - v_rel
    upper_vis = (w_front > 0.45) & (y_cam > 0.54)
    upper_colored = bool(int((upper_vis & ~((val_f > 0.76) & (sat_f < 0.18))).sum()) > 0.52 * max(1, int(upper_vis.sum())))
    if upper_colored:
        crown_glare = (y_cam > 0.76) & (val_f > 0.75) & (sat_f < 0.18) & (cos_theta < 0.65)
        w_front = np.where(crown_glare, w_front * 0.20, w_front)

    # v9.5 Exact Multi-View Fusion (when Back / Top painted views are supplied!):
    # Projects each extra view via its EXACT known orthographic camera matrix + Z-buffer + depth-jump guard
    # so back & top surfaces get REAL crisp texture instead of blurry harmonic smearing!
    n_extra_used = 0
    if extra_views:
        # Recover world-space position & normal of each valid UV texel by inverting R_cam
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            p_world_tex = np.ascontiguousarray(pc) @ R_cam + v_center[None, :]
            n_world_tex = np.ascontiguousarray(nc) @ R_cam
        n_world_tex = n_world_tex / np.maximum(np.linalg.norm(n_world_tex, axis=1, keepdims=True), 1e-8)

        w_acc = (w_front * 1.15).copy()
        rgb_acc = (w_acc[:, None]) * front_rgb

        for ev in extra_views:
            ev_img_p = Path(ev["image"])
            if not ev_img_p.is_file():
                continue
            ev_yaw = float(ev["yaw_deg"])
            ev_pitch = float(ev["pitch_deg"])
            ev_roll = float(ev.get("roll_deg", 0.0))
            ev_w_mul = float(ev.get("weight", 0.90))
            ev_pad = float(ev.get("pad_frac", 0.14))
            ev_res = int(ev.get("res", 512))

            R_ev = _rot_matrix_ypr(ev_yaw, ev_pitch, ev_roll)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                vc_ev = np.ascontiguousarray(v_welded - v_center) @ R_ev.T
            xmin_e, xmax_e = float(vc_ev[:, 0].min()), float(vc_ev[:, 0].max())
            ymin_e, ymax_e = float(vc_ev[:, 1].min()), float(vc_ev[:, 1].max())
            side_e = max(max(xmax_e - xmin_e, 1e-6), max(ymax_e - ymin_e, 1e-6))
            cx_e, cy_e = 0.5 * (xmin_e + xmax_e), 0.5 * (ymin_e + ymax_e)
            sc_e = (float(ev_res) * (1.0 - 2.0 * ev_pad)) / side_e

            # Rasterize exact Z-buffer for this camera view
            zbuf_e, cam_bb_e, z_par_e = _rasterize_zbuffer(vc_ev, np.asarray(mesh.faces, dtype=np.int32), res=512)
            zbuf_e_max = cv2.dilate(zbuf_e, np.ones((3, 3), dtype=np.float32))
            diag_e = float(np.sqrt((xmax_e - xmin_e) ** 2 + (ymax_e - ymin_e) ** 2 + float(vc_ev[:, 2].max() - vc_ev[:, 2].min()) ** 2))
            z_tol_e = 0.022 * max(diag_e, 1e-4)
            safe_d_e = _compute_depth_jump_guard(zbuf_e_max, diag_e)

            # Load & calibrate painted view image, strictly stripping white background using exact 3D mask + interior hole check
            ev_im = Image.open(ev_img_p).convert("RGB")
            if ev_im.size != (ev_res, ev_res):
                ev_im = ev_im.resize((ev_res, ev_res), Image.Resampling.LANCZOS)
            ev_rgb_u8 = np.asarray(ev_im, dtype=np.uint8)
            # Exact foreground pixel mask in img2img space: exclude near-white studio background
            ev_dist_w = np.linalg.norm(ev_rgb_u8.astype(np.float32) - 255.0, axis=2)
            ev_fg = ev_dist_w > 18.0
            ev_dist_in = distance_transform_edt(ev_fg)
            ev_fg_core = ev_dist_in >= 2.5
            if int(ev_fg_core.sum()) < 200:
                ev_fg_core = ev_fg
            ev_cal = _calibrate_pbr_albedo(ev_rgb_u8.astype(np.float32) / 255.0, gamma=1.28, sat_boost=1.12)
            ev_cal = _harmonize_view_to_front_lab(ev_cal, ev_fg_core, img_info["rgb_cal"], img_info["fg_core"])
            _, ev_near = distance_transform_edt(~ev_fg_core, return_indices=True)
            ev_extrap = ev_cal[ev_near[0], ev_near[1]]

            # Project UV texels into this exact camera view
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                pc_e = np.ascontiguousarray(p_world_tex - v_center[None, :]) @ R_ev.T
                nc_e = np.ascontiguousarray(n_world_tex) @ R_ev.T
            cos_e = nc_e[:, 2]

            u_e_rel = np.clip((pc_e[:, 0] - float(cam_bb_e[0])) / max(float(cam_bb_e[2] - cam_bb_e[0]), 1e-6), 0.0, 1.0)
            v_e_rel = np.clip((float(cam_bb_e[3]) - pc_e[:, 1]) / max(float(cam_bb_e[3] - cam_bb_e[1]), 1e-6), 0.0, 1.0)
            zx_e = np.clip(np.rint(float(z_par_e[0]) + u_e_rel * float(z_par_e[1])).astype(np.int32), 0, 511)
            zy_e = np.clip(np.rint(float(z_par_e[0]) + v_e_rel * float(z_par_e[1])).astype(np.int32), 0, 511)
            vis_e = (pc_e[:, 2] >= (zbuf_e_max[zy_e, zx_e] - z_tol_e)) & safe_d_e[zy_e, zx_e]

            px_e = (pc_e[:, 0] - cx_e) * sc_e + ev_res * 0.5
            py_e = (cy_e - pc_e[:, 1]) * sc_e + ev_res * 0.5
            in_bounds = (px_e >= 2.0) & (px_e <= ev_res - 3.0) & (py_e >= 2.0) & (py_e <= ev_res - 3.0)
            in_fg_e = _bilinear_sample(ev_fg.astype(np.float32), px_e, py_e)
            ev_rgb_s = _bilinear_sample(ev_extrap, px_e, py_e)

            te = np.clip((cos_e - 0.30) / (0.64 - 0.30), 0.0, 1.0)
            sm_e = te * te * (3.0 - 2.0 * te)
            we_raw = (sm_e ** 1.5) * vis_e.astype(np.float32) * in_bounds.astype(np.float32) * np.clip((in_fg_e - 0.35) / 0.50, 0.0, 1.0)

            # E17 Seam-Exact Overlap Harmonization: match RGB gain/exposure directly on shared visible 3D texels!
            overlap = (w_front > 0.28) & (we_raw > 0.22)
            if int(overlap.sum()) >= 200:
                f_ov = front_rgb[overlap]
                e_ov = ev_rgb_s[overlap]
                gain = np.clip(
                    (np.median(f_ov, axis=0) + 0.04) / np.maximum(np.median(e_ov, axis=0) + 0.04, 0.05),
                    0.78,
                    1.28,
                ).astype(np.float32)
                ev_rgb_s = np.clip(ev_rgb_s * (0.45 + 0.55 * gain[None, :]), 0.0, 1.0)

            # Only let extra views override where Front is NOT already strongly confident, with smooth cosine blend!
            front_guard = np.clip(1.0 - w_front * 0.88, 0.08, 1.0)
            we = we_raw * ev_w_mul * front_guard

            rgb_acc += we[:, None] * ev_rgb_s
            w_acc += we
            n_extra_used += 1

        # Normalize accumulated multi-view RGB and gently blend harmonic fallback only in tiny unseen crevices
        w_blend = np.clip(w_acc, 0.0, 1.0)[:, None]
        mv_rgb = rgb_acc / np.maximum(w_acc[:, None], 1e-5)
        final_rgb_vec = w_blend * mv_rgb + (1.0 - w_blend) * back_harm
    else:
        wf = w_front[:, None]
        final_rgb_vec = wf * front_rgb + (1.0 - wf) * back_harm

    # Assemble 1024x1024 texture canvas + dilate outside UV islands (eliminates mipmap black seams!)
    tex_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    tex_rgb[vy, vx] = np.clip(final_rgb_vec, 0.0, 1.0)
    _, uv_nearest = distance_transform_edt(~valid_mask, return_indices=True)
    tex_filled = tex_rgb[uv_nearest[0], uv_nearest[1]]
    tex_u8 = np.clip(np.rint(tex_filled * 255.0), 0, 255).astype(np.uint8)
    tex_pil = Image.fromarray(tex_u8, mode="RGB")

    # Optionally render exact orthographic Back + Top-3/4 seed views of Pass-1 textured mesh for Z-Image-Turbo img2img!
    rendered_views: list[dict[str, Any]] = []
    if render_views_dir is not None:
        render_views_dir.mkdir(parents=True, exist_ok=True)
        vn_uv = vn_welded[vmapping]
        view_specs = [
            ("back", 180.0, 12.0, 0.0, 0.92),
            ("top", 25.0, 52.0, 0.0, 0.85),
        ]
        for vname, vyaw, vpitch, vroll, vw in view_specs:
            vim, vmeta = _render_mesh_ortho_view(
                verts_uv, vn_uv, faces_uv, uvs_f, tex_filled, v_center,
                yaw_deg=vyaw, pitch_deg=vpitch, roll_deg=vroll, res=512, pad_frac=0.14,
            )
            vp = render_views_dir / f"init_{vname}.png"
            vim.save(str(vp))
            rendered_views.append({"name": vname, "init_image": str(vp), "weight": vw, "pad_frac": 0.14, **vmeta})
        (render_views_dir / "views_meta.json").write_text(json.dumps(rendered_views, indent=2), encoding="utf-8")

    if save_texture_png is not None:
        save_texture_png.parent.mkdir(parents=True, exist_ok=True)
        tex_pil.save(str(save_texture_png))

    bake_s = round(time.monotonic() - t_bake, 2)

    # 7. Export Clean Matte-Satin PBR Textured .glb
    mat = trimesh.visual.material.PBRMaterial(
        name="Pocket3D_AlignedUV_PBR",
        baseColorTexture=tex_pil,
        baseColorFactor=[255, 255, 255, 255],
        roughnessFactor=0.72,
        metallicFactor=0.02,
    )
    uv_mesh.visual = trimesh.visual.TextureVisuals(uv=uvs_f, material=mat)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    uv_mesh.export(str(out_glb))

    ext = [round(float(x) * 1000.0, 1) for x in uv_mesh.extents] if uv_mesh.extents is not None else [0.0, 0.0, 0.0]
    front_cov = round(float((w_front > 0.35).mean()), 4) if len(w_front) else 0.0
    return {
        "ok": True,
        "engine": "hunyuan3d_multiview_uv_v9_5" if n_extra_used > 0 else "hunyuan3d_aligned_uv_v9_5",
        "extra_views_used": n_extra_used,
        "rendered_views": rendered_views,
        "glb_path": str(out_glb),
        "glb_bytes": out_glb.stat().st_size,
        "texture_size": tex_size,
        "texture_png": str(save_texture_png) if save_texture_png else None,
        "raw_faces": int(raw_faces),
        "vertices": int(len(uv_mesh.vertices)),
        "faces": int(len(uv_mesh.faces)),
        "mesh_count": 1,
        "extents_mm": ext,
        "watertight": bool(mesh.is_watertight),
        "has_uv_texture": True,
        "front_coverage": front_cov,
        "pose": pose,
        "decimate_seconds": dec_s,
        "harmonic_solve_seconds": harm_s,
        "uv_unwrap_seconds": uv_s,
        "bake_seconds": bake_s,
        "used_uv_cache": used_uv_cache,
        "delight": img_info.get("delight_meta", {"delight_mode": delight_mode}),
        "total_texture_seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pocket3D v10 Silhouette-Aligned UV + Harmonic Laplacian Baker")
    ap.add_argument("--mesh-glb", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--tex-size", type=int, default=1024)
    ap.add_argument("--target-faces", type=int, default=55000)
    ap.add_argument("--no-rotate-front", action="store_true")
    ap.add_argument("--save-tex", type=Path, default=None)
    ap.add_argument("--render-views-dir", type=Path, default=None)
    ap.add_argument("--extra-views-json", type=Path, default=None)
    ap.add_argument("--uv-cache", type=Path, default=None)
    ap.add_argument("--delight-mode", choices=["off", "auto", "neural"], default="off")
    args = ap.parse_args()

    extra_v = None
    if args.extra_views_json and args.extra_views_json.is_file():
        extra_v = json.loads(args.extra_views_json.read_text(encoding="utf-8"))

    res = bake_aligned_uv_texture(
        args.mesh_glb,
        args.image,
        args.out_glb,
        tex_size=args.tex_size,
        target_faces=args.target_faces,
        rotate_front_to_plus_z=not args.no_rotate_front,
        save_texture_png=args.save_tex,
        render_views_dir=args.render_views_dir,
        extra_views=extra_v,
        uv_cache_path=args.uv_cache,
        delight_mode=args.delight_mode,
    )
    print("__ALIGNED_UV__" + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
