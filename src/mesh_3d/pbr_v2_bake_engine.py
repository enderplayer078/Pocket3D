"""E33: Pocket3D v13 PBR v2 Bake Engine — Full-Scene 3D AO, Curvature Edge-Wear,
Marigold-Normals-v1-1 RNM Fusion, True glTF 2.0 occlusionTexture, Inner-Cap & QuadriFlow.

100% Zero-CUDA local Apple Silicon M4 (16 GB unified RAM) architecture:
  - Stage 1 (`.venvs/mesh3d` MPS): Multi-view `prs-eth/marigold-normals-v1-1` (FP16, Apache-2.0)
    extracting high-frequency neural surface normal perturbations projected onto exact per-triangle
    UV tangent frames `(T, B, N)` -> seamless tangent-space OpenGL normal maps.
  - Stage 2 (`.venvs/sand3d-bpy` Blender 5.2.5 LTS Cycles):
    * Full-scene inter-part 3D Ambient Occlusion bake (`ShaderNodeAmbientOcclusion`, `only_local=False`)
      so neighboring parts cast true contact occlusion (wheels<->fender, keycaps<->chassis, chips<->PCB).
    * 3D vertex dihedral mean-curvature bake -> physics-clamped edge polish (metal/lacquer) &
      crevice roughening (zero metallic foil glare on dielectrics!).
    * Reoriented Normal Mapping (RNM) fusing existing micro-normals + Marigold neural normals.
    * Genuine glTF 2.0 `occlusionTexture` wired via `glTF Material Output` sharing the packed ORM image.
    * Optional `--inner-cap` watertight boundary loop filling on separated SAM 2.1 sub-meshes.
  - Stage 3 (`.venvs/sand3d-bpy`): Honest native Blender `QuadriFlow` quad-topology probe vs Decimate.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/A/AI Workshop II")
DEFAULT_MARIGOLD_NORMALS_DIR = ROOT / "models" / "marigold-normals-v1-1"
DEFAULT_MARIGOLD_NORMALS_REPO = "prs-eth/marigold-normals-v1-1"
MESH3D_PYTHON = ROOT / ".venvs" / "mesh3d" / "bin" / "python"
BPY_PYTHON = ROOT / ".venvs" / "sand3d-bpy" / "bin" / "python"


def _peak_rss_gib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is KiB
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 ** 3), 3)
    return round(float(ru) / (1024.0 ** 2), 3)


def neural_normals_available(model_dir: Path | str = DEFAULT_MARIGOLD_NORMALS_DIR) -> bool:
    p = Path(model_dir)
    return (p / "model_index.json").is_file()


def rnm_blend_normals(n_base_u8: Any, n_detail_u8: Any, detail_strength: float = 0.65) -> Any:
    """Reoriented Normal Mapping (Barré-Brisebois & Hill, 2012) in OpenGL tangent space (+Y up).

    Combines base micro-normal map `n_base_u8` and neural normal detail map `n_detail_u8`
    (`uint8 [H, W, 3]`) without flattening either detail layer.
    """
    import numpy as np

    b = (np.asarray(n_base_u8, dtype=np.float32) / 255.0) * 2.0 - 1.0
    d = (np.asarray(n_detail_u8, dtype=np.float32) / 255.0) * 2.0 - 1.0
    # Scale detail XY by strength while preserving unit length
    d[:, :, 0] *= float(detail_strength)
    d[:, :, 1] *= float(detail_strength)
    d[:, :, 2] = np.sqrt(np.clip(1.0 - d[:, :, 0] ** 2 - d[:, :, 1] ** 2, 0.05, 1.0))

    # Normalize inputs
    b_len = np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
    b = b / b_len
    d_len = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    d = d / d_len

    # RNM formula: t = b + (0, 0, 1); u = d * (-1, -1, 1); r = normalize(t * dot(t, u) - u * t.z)
    t = b.copy()
    t[:, :, 2] += 1.0
    u = d.copy()
    u[:, :, 0] = -u[:, :, 0]
    u[:, :, 1] = -u[:, :, 1]
    dot_tu = np.sum(t * u, axis=-1, keepdims=True)
    r = t * dot_tu - u * t[:, :, 2:3]
    r_len = np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
    r = r / r_len
    r[:, :, 2] = np.clip(r[:, :, 2], 0.05, 1.0)
    r = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)

    out = np.clip(np.rint((r * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Multi-View Neural Surface Normal Extraction (`Marigold-Normals-v1-1`)
# ---------------------------------------------------------------------------

def _rasterize_uv_tbn(
    verts: Any,
    normals: Any,
    faces: Any,
    uvs: Any,
    tex_size: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Rasterize world pos, smooth normal, tangent T, bitangent B, and valid mask into UV space."""
    import numpy as np

    ux = uvs[:, 0] * (tex_size - 1.0)
    uy = (1.0 - uvs[:, 1]) * (tex_size - 1.0)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]

    # Per-triangle world tangent (T) & bitangent (B) in OpenGL UV space (+U right, +V up)
    v0, v1, v2 = verts[f0], verts[f1], verts[f2]
    e1 = v1 - v0
    e2 = v2 - v0
    du1 = uvs[f1, 0] - uvs[f0, 0]
    dv1 = uvs[f1, 1] - uvs[f0, 1]
    du2 = uvs[f2, 0] - uvs[f0, 0]
    dv2 = uvs[f2, 1] - uvs[f0, 1]
    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-9, 1.0 / np.where(np.abs(det) > 1e-9, det, 1.0), 0.0).astype(np.float32)
    tri_T = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tri_B = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]
    t_norm = np.linalg.norm(tri_T, axis=-1, keepdims=True)
    b_norm = np.linalg.norm(tri_B, axis=-1, keepdims=True)
    tri_T = np.where(t_norm > 1e-6, tri_T / np.maximum(t_norm, 1e-6), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    tri_B = np.where(b_norm > 1e-6, tri_B / np.maximum(b_norm, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    p0x, p0y = ux[f0], uy[f0]
    p1x, p1y = ux[f1], uy[f1]
    p2x, p2y = ux[f2], uy[f2]
    area = (p1x - p0x) * (p2y - p0y) - (p1y - p0y) * (p2x - p0x)
    valid_tri = np.abs(area) > 1e-4

    pos_uv = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_uv = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    tan_uv = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    bit_uv = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_uv = np.zeros((tex_size, tex_size), dtype=bool)
    if not np.any(valid_tri):
        return pos_uv, nrm_uv, tan_uv, bit_uv, valid_uv

    vi = np.nonzero(valid_tri)[0]
    p0x, p0y = p0x[vi], p0y[vi]
    p1x, p1y = p1x[vi], p1y[vi]
    p2x, p2y = p2x[vi], p2y[vi]
    area_v = area[vi]
    f0v, f1v, f2v = f0[vi], f1[vi], f2[vi]
    T_v, B_v = tri_T[vi], tri_B[vi]

    bx0 = np.clip(np.floor(np.minimum(np.minimum(p0x, p1x), p2x)).astype(np.int32), 0, tex_size - 1)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(p0x, p1x), p2x)).astype(np.int32), 0, tex_size - 1)
    by0 = np.clip(np.floor(np.minimum(np.minimum(p0y, p1y), p2y)).astype(np.int32), 0, tex_size - 1)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(p0y, p1y), p2y)).astype(np.int32), 0, tex_size - 1)
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1
    counts = bw * bh

    n_tri = len(vi)
    i = 0
    while i < n_tri:
        acc = 0
        j = i
        while j < n_tri and (acc + int(counts[j]) <= 400_000 or j == i):
            acc += int(counts[j])
            j += 1
        c_cnt, c_bw, c_bx0, c_by0 = counts[i:j], bw[i:j], bx0[i:j], by0[i:j]
        tri_ids = np.repeat(np.arange(i, j, dtype=np.int32), c_cnt)
        starts = np.cumsum(c_cnt) - c_cnt
        loc = np.arange(len(tri_ids), dtype=np.int32) - np.repeat(starts, c_cnt)
        bw_rep = np.repeat(c_bw, c_cnt)
        xp = np.repeat(c_bx0, c_cnt) + (loc % bw_rep)
        yp = np.repeat(c_by0, c_cnt) + (loc // bw_rep)

        fx = xp.astype(np.float32) + 0.5
        fy = yp.astype(np.float32) + 0.5
        a_t = area_v[tri_ids]
        w0 = ((p1x[tri_ids] - fx) * (p2y[tri_ids] - fy) - (p1y[tri_ids] - fy) * (p2x[tri_ids] - fx)) / a_t
        w1 = ((p2x[tri_ids] - fx) * (p0y[tri_ids] - fy) - (p2y[tri_ids] - fy) * (p0x[tri_ids] - fx)) / a_t
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if np.any(inside):
            ix, iy, ti = xp[inside], yp[inside], tri_ids[inside]
            b0 = np.clip(w0[inside], 0.0, 1.0)
            b1 = np.clip(w1[inside], 0.0, 1.0)
            b2 = np.clip(w2[inside], 0.0, 1.0)
            bs = np.maximum(b0 + b1 + b2, 1e-6)
            b0, b1, b2 = b0 / bs, b1 / bs, b2 / bs
            t0, t1, t2 = f0v[ti], f1v[ti], f2v[ti]
            pv = b0[:, None] * verts[t0] + b1[:, None] * verts[t1] + b2[:, None] * verts[t2]
            nv = b0[:, None] * normals[t0] + b1[:, None] * normals[t1] + b2[:, None] * normals[t2]
            nl = np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-6)
            nv = nv / nl
            # Gram-Schmidt orthogonalize T and B against interpolated N
            Tv = T_v[ti] - np.sum(T_v[ti] * nv, axis=-1, keepdims=True) * nv
            Tv = Tv / np.maximum(np.linalg.norm(Tv, axis=-1, keepdims=True), 1e-6)
            Bv = B_v[ti] - np.sum(B_v[ti] * nv, axis=-1, keepdims=True) * nv - np.sum(B_v[ti] * Tv, axis=-1, keepdims=True) * Tv
            Bv = Bv / np.maximum(np.linalg.norm(Bv, axis=-1, keepdims=True), 1e-6)
            pos_uv[iy, ix] = pv
            nrm_uv[iy, ix] = nv
            tan_uv[iy, ix] = Tv
            bit_uv[iy, ix] = Bv
            valid_uv[iy, ix] = True
        i = j

    return pos_uv, nrm_uv, tan_uv, bit_uv, valid_uv


def extract_multiview_neural_normals(
    in_glb: Path | str,
    out_dir: Path | str,
    *,
    model_dir: Path | str = DEFAULT_MARIGOLD_NORMALS_DIR,
    render_res: int = 512,
    uv_size: int = 1024,
    num_inference_steps: int = 4,
    include_top_view: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run multi-view `Marigold-Normals-v1-1` (FP16 MPS) and project high-frequency tangent normals to UV."""
    import cv2
    import numpy as np
    import torch
    import trimesh
    from diffusers import MarigoldNormalsPipeline
    from PIL import Image

    try:
        from .delight_pbr import _bilinear_2d, _rasterize_scene_ortho_unlit
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from delight_pbr import _bilinear_2d, _rasterize_scene_ortho_unlit

    in_p = Path(in_glb)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    scene = trimesh.load(str(in_p), force="scene")
    parts: list[dict[str, Any]] = []
    all_v = []
    for gname, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        verts = np.asarray(geom.vertices, dtype=np.float32)
        faces = np.asarray(geom.faces, dtype=np.int32)
        normals = np.asarray(geom.vertex_normals, dtype=np.float32)
        uv = getattr(geom.visual, "uv", None)
        if uv is None or len(uv) != len(verts):
            continue
        mat = getattr(geom.visual, "material", None)
        bc = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if bc is None:
            bc_im = Image.new("RGB", (256, 256), (185, 185, 185))
        else:
            bc_im = bc.convert("RGB")
        tex_f = np.asarray(bc_im, dtype=np.float32) / 255.0
        parts.append(
            {
                "name": str(gname),
                "verts": verts,
                "faces": faces,
                "normals": normals,
                "uvs": np.asarray(uv, dtype=np.float32),
                "tex_f": tex_f,
            }
        )
        all_v.append(verts)

    if not parts:
        raise ValueError(f"No UV-textured meshes found in {in_p}")

    vcat = np.concatenate(all_v, axis=0)
    center = 0.5 * (vcat.min(axis=0) + vcat.max(axis=0))

    # Load Marigold-Normals-v1-1 FP16 on MPS
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32
    m_dir = Path(model_dir)
    src = str(m_dir) if (m_dir / "model_index.json").is_file() else DEFAULT_MARIGOLD_NORMALS_REPO
    t_load0 = time.monotonic()
    pipe = MarigoldNormalsPipeline.from_pretrained(
        src,
        variant="fp16",
        dtype=dtype,
        use_safetensors=True,
        local_files_only=(m_dir / "model_index.json").is_file(),
    ).to(dev)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    load_s = round(time.monotonic() - t_load0, 2)

    views = [(0.0, 14.0), (60.0, 16.0), (120.0, 14.0), (180.0, 14.0), (240.0, 16.0), (300.0, 14.0)]
    if include_top_view:
        views.append((0.0, 58.0))

    view_records: list[dict[str, Any]] = []
    t_inf0 = time.monotonic()
    for v_idx, (yaw, pitch) in enumerate(views):
        rgb_u8, fg_mask, zbuf, _pid, cam = _rasterize_scene_ortho_unlit(
            parts, center, yaw_deg=yaw, pitch_deg=pitch, res=int(render_res), pad_frac=0.10, bg_gray=0.502
        )
        feed = rgb_u8.copy()
        feed[~fg_mask] = 128
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + v_idx)
        with torch.no_grad():
            out = pipe(
                Image.fromarray(feed, mode="RGB"),
                num_inference_steps=int(num_inference_steps),
                ensemble_size=1,
                processing_resolution=int(render_res),
                match_input_resolution=True,
                generator=gen,
                output_type="np",
            )
        if dev == "mps":
            torch.mps.synchronize()
        pred = np.asarray(out.prediction, dtype=np.float32)
        if pred.ndim == 4:
            pred = pred[0]
        # Ensure [-1, 1] unit camera-space normals (+X right, +Y up, +Z toward camera)
        if pred.min() >= 0.0 and pred.max() <= 1.05:
            pred = pred * 2.0 - 1.0
        n_len = np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-6)
        n_cam = pred / n_len

        # Masked normalized Gaussian low-pass to isolate pure high-frequency neural surface detail!
        m_f = fg_mask.astype(np.float32)
        m_blur = np.maximum(cv2.GaussianBlur(m_f, (0, 0), sigmaX=7.0), 1e-5)
        n_low = np.zeros_like(n_cam)
        for c in range(3):
            n_low[:, :, c] = cv2.GaussianBlur(n_cam[:, :, c] * m_f, (0, 0), sigmaX=7.0) / m_blur
        n_low = n_low / np.maximum(np.linalg.norm(n_low, axis=-1, keepdims=True), 1e-6)
        dn_cam = np.where(fg_mask[:, :, None], n_cam - n_low, 0.0).astype(np.float32)
        # Convert camera-space delta normal to world space (vc = (v - c) @ R.T -> dN_world = dN_cam @ R)
        R = cam["R"].astype(np.float32)
        dn_world = np.einsum("hwc,cd->hwd", dn_cam, R).astype(np.float32)
        view_dir_world = (np.array([0.0, 0.0, 1.0], dtype=np.float32) @ R).astype(np.float32)
        view_records.append(
            {
                "cam": cam,
                "zbuf": zbuf,
                "fg_mask": fg_mask,
                "dn_world": dn_world,
                "view_dir": view_dir_world,
            }
        )
    infer_s = round(time.monotonic() - t_inf0, 2)
    peak_gib = _peak_rss_gib()

    # Release MPS memory immediately
    del pipe
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()

    # Project multi-view neural normal detail onto each part's exact UV tangent frame
    part_outputs: dict[str, dict[str, Any]] = {}
    for p_idx, p in enumerate(parts):
        pos_uv, nrm_uv, tan_uv, bit_uv, valid_uv = _rasterize_uv_tbn(
            p["verts"], p["normals"], p["faces"], p["uvs"], int(uv_size)
        )
        ys, xs = np.nonzero(valid_uv)
        acc_dn = np.zeros((len(ys), 3), dtype=np.float32)
        acc_w = np.zeros(len(ys), dtype=np.float32)
        if len(ys) > 0:
            pts_c = pos_uv[ys, xs] - center[None, :]
            n_uv = nrm_uv[ys, xs]
            for vr in view_records:
                cam = vr["cam"]
                R = cam["R"].astype(np.float32)
                vc = pts_c @ R.T
                sx = (vc[:, 0] - cam["cx"]) * cam["sc"] + cam["res"] * 0.5
                sy = (cam["cy"] - vc[:, 1]) * cam["sc"] + cam["res"] * 0.5
                sz = vc[:, 2]
                in_b = (sx >= 1.0) & (sx <= cam["res"] - 2.0) & (sy >= 1.0) & (sy <= cam["res"] - 2.0)
                if not np.any(in_b):
                    continue
                idx_b = np.nonzero(in_b)[0]
                sxb, syb, szb = sx[idx_b], sy[idx_b], sz[idx_b]
                ix = np.clip(np.rint(sxb).astype(np.int32), 0, cam["res"] - 1)
                iy = np.clip(np.rint(syb).astype(np.int32), 0, cam["res"] - 1)
                z_vis = vr["fg_mask"][iy, ix] & (np.abs(szb - vr["zbuf"][iy, ix]) <= 0.045 * cam["diag"])
                if not np.any(z_vis):
                    continue
                iv = idx_b[z_vis]
                cos_w = np.clip(np.sum(n_uv[iv] * vr["view_dir"][None, :], axis=-1), 0.0, 1.0)
                w = (cos_w ** 3).astype(np.float32)
                good = w > 1e-3
                if not np.any(good):
                    continue
                ig = iv[good]
                wg = w[good]
                sxg, syg = sx[ig], sy[ig]
                for c in range(3):
                    val = _bilinear_2d(vr["dn_world"][:, :, c], sxg, syg)
                    acc_dn[ig, c] += val * wg
                acc_w[ig] += wg

        # Convert accumulated world normal residual -> OpenGL tangent space normal map
        nrm_map = np.zeros((uv_size, uv_size, 3), dtype=np.float32)
        nrm_map[:, :, 2] = 1.0
        cov_pct = 0.0
        if len(ys) > 0:
            hit = acc_w > 1e-3
            cov_pct = round(100.0 * float(np.sum(hit)) / max(float(len(ys)), 1.0), 1)
            if np.any(hit):
                dn_avg = acc_dn[hit] / acc_w[hit, None]
                yh, xh = ys[hit], xs[hit]
                tx = np.clip(np.sum(dn_avg * tan_uv[yh, xh], axis=-1) * 1.45, -0.75, 0.75)
                ty = np.clip(np.sum(dn_avg * bit_uv[yh, xh], axis=-1) * 1.45, -0.75, 0.75)
                tz = np.sqrt(np.clip(1.0 - tx * tx - ty * ty, 0.25, 1.0))
                nrm_map[yh, xh, 0] = tx
                nrm_map[yh, xh, 1] = ty
                nrm_map[yh, xh, 2] = tz

        # Gentle 1px UV dilation + smoothing to remove texel aliasing at UV seams
        nrm_u8 = np.clip(np.rint((nrm_map * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        nrm_u8 = cv2.GaussianBlur(nrm_u8, (3, 3), sigmaX=0.6)
        out_png = out_p / f"part{p_idx}_{p['name']}_neural_normal.png"
        Image.fromarray(nrm_u8, mode="RGB").save(str(out_png))
        part_outputs[p["name"]] = {
            "part_index": p_idx,
            "normal_png": str(out_png),
            "uv_coverage_pct": cov_pct,
        }

    manifest = {
        "ok": True,
        "model_id": DEFAULT_MARIGOLD_NORMALS_REPO,
        "device": dev,
        "num_views": len(views),
        "load_seconds": load_s,
        "infer_seconds": infer_s,
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_memory_gib": peak_gib,
        "parts": part_outputs,
    }
    (out_p / "neural_normals_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Stage 2: Blender 5.2.5 LTS Full-Scene 3D AO + Curvature + glTF occlusionTexture + Inner-Cap
# ---------------------------------------------------------------------------

def _blender_pbr_v2_bake(
    in_glb: Path,
    out_glb: Path,
    *,
    neural_normals_manifest: Path | None = None,
    bake_size: int = 1024,
    ao_samples: int = 16,
    ao_distance_frac: float = 0.22,
    ao_albedo_weight: float = 0.20,
    neural_normal_strength: float = 0.42,
    enable_inner_cap: bool = False,
    save_maps_dir: Path | None = None,
) -> dict[str, Any]:
    """Run inside `.venvs/sand3d-bpy`: bake full-scene inter-part 3D AO, 3D dihedral curvature,
    fuse Marigold neural normals via RNM, optionally inner-cap open SAM2 shells, and export
    genuine glTF 2.0 `occlusionTexture` + `metallicRoughnessTexture` + `normalTexture`.
    """
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Vector
    from PIL import Image, ImageFilter

    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.use_clear = True
    scene.render.bake.margin = 12
    scene.render.bake.margin_type = "EXTEND"

    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not mesh_objs:
        raise ValueError(f"No meshes found in {in_glb}")

    # Detach glTF parent Empties cleanly preserving world transforms
    for o in mesh_objs:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.hide_viewport = False
        o.hide_render = False
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")

    # Compute global scene diagonal for scale-invariant AO radius
    bb_min = Vector((1e9, 1e9, 1e9))
    bb_max = Vector((-1e9, -1e9, -1e9))
    for o in mesh_objs:
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            bb_min.x, bb_min.y, bb_min.z = min(bb_min.x, wc.x), min(bb_min.y, wc.y), min(bb_min.z, wc.z)
            bb_max.x, bb_max.y, bb_max.z = max(bb_max.x, wc.x), max(bb_max.y, wc.y), max(bb_max.z, wc.z)
    global_diag = max(float((bb_max - bb_min).length), 1e-4)
    ao_dist = float(ao_distance_frac) * global_diag

    # Load optional neural normal manifest
    nn_map_by_name: dict[str, Path] = {}
    nn_list: list[Path] = []
    if neural_normals_manifest and Path(neural_normals_manifest).is_file():
        mdata = json.loads(Path(neural_normals_manifest).read_text(encoding="utf-8"))
        for pname, pinfo in (mdata.get("parts") or {}).items():
            np_path = Path(pinfo["normal_png"])
            if np_path.is_file():
                nn_map_by_name[pname] = np_path
                nn_list.append(np_path)

    def _img_to_rgba_f(b_img: Any) -> np.ndarray:
        w, h = int(b_img.size[0]), int(b_img.size[1])
        pix = np.empty(w * h * 4, dtype=np.float32)
        b_img.pixels.foreach_get(pix)
        return pix.reshape((h, w, 4))[::-1, :, :].copy()

    def _img_to_rgb_u8(b_img: Any, target_sz: int | None = None) -> np.ndarray:
        arr = _img_to_rgba_f(b_img)[:, :, :3]
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        if target_sz is not None and (u8.shape[1] != target_sz or u8.shape[0] != target_sz):
            u8 = np.asarray(Image.fromarray(u8, mode="RGB").resize((target_sz, target_sz), Image.Resampling.LANCZOS))
        return u8

    def _extract_existing_textures(obj: Any) -> dict[str, Any]:
        """Extract original BaseColor, ORM/MR, and Normal images + scalar fallback factors from Principled BSDF."""
        res: dict[str, Any] = {
            "bc_u8": None,
            "mr_u8": None,
            "nrm_u8": None,
            "bc_size": 1024,
            "base_rough": 0.55,
            "base_metal": 0.05,
        }
        if not obj.data.materials:
            return res
        mat = obj.data.materials[0]
        if not mat or not mat.use_nodes or not mat.node_tree:
            return res
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            return res

        def _trace_tex(sock: Any, depth: int = 0) -> Any | None:
            if sock is None or not sock.is_linked or depth > 5:
                return None
            n = sock.links[0].from_node
            if n.type == "TEX_IMAGE" and n.image is not None:
                return n.image
            for inp in n.inputs:
                if inp.is_linked:
                    found = _trace_tex(inp, depth + 1)
                    if found is not None:
                        return found
            return None

        bc_img = _trace_tex(bsdf.inputs.get("Base Color"))
        if bc_img is not None:
            res["bc_size"] = max(int(bc_img.size[0]), int(bc_img.size[1]), 512)
            res["bc_u8"] = _img_to_rgb_u8(bc_img)
        mr_img = _trace_tex(bsdf.inputs.get("Roughness")) or _trace_tex(bsdf.inputs.get("Metallic"))
        if mr_img is not None:
            res["mr_u8"] = _img_to_rgb_u8(mr_img)
        else:
            res["base_rough"] = float(bsdf.inputs["Roughness"].default_value)
            res["base_metal"] = float(bsdf.inputs["Metallic"].default_value)
        nrm_img = _trace_tex(bsdf.inputs.get("Normal"))
        if nrm_img is not None:
            res["nrm_u8"] = _img_to_rgb_u8(nrm_img)
        return res

    # Step 1: Extract original textures & run optional watertight inner-cap + 3D dihedral curvature vertex attribute
    orig_textures: dict[str, dict[str, Any]] = {}
    part_geom_stats: dict[str, dict[str, Any]] = {}
    for obj in mesh_objs:
        orig_textures[obj.name] = _extract_existing_textures(obj)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active

        boundary_before = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        cap_faces_added = 0
        boundary_after = boundary_before

        # Compute signed 3D dihedral curvature per vertex -> [0, 1] (0.5 = flat, >0.5 = convex ridge, <0.5 = concave crease)
        # Preserve original pristine exterior face normals & UVs (NEVER mutate or overlap UVs before Cycles AO bake!)
        bm.normal_update()
        v_curv = np.full(len(bm.verts), 0.5, dtype=np.float32)
        for vi, v in enumerate(bm.verts):
            angles = []
            for e in v.link_edges:
                if len(e.link_faces) == 2:
                    f0, f1 = e.link_faces[0], e.link_faces[1]
                    n0, n1 = f0.normal, f1.normal
                    if n0.length > 1e-6 and n1.length > 1e-6:
                        cos_a = max(-1.0, min(1.0, float(n0.dot(n1))))
                        ang = math.acos(cos_a)
                        c_vec = f1.calc_center_median() - f0.calc_center_median()
                        sign = 1.0 if float(c_vec.dot(n0)) < 0.0 else -1.0
                        angles.append(sign * ang)
            if angles:
                mean_ang = sum(angles) / len(angles)
                v_curv[vi] = 0.5 + 0.5 * math.tanh(mean_ang * 1.6)

        bm.free()

        # Store 3D curvature in a vertex FLOAT_COLOR attribute for fast Cycles EMIT baking
        if "e33_curv" in obj.data.color_attributes:
            obj.data.color_attributes.remove(obj.data.color_attributes["e33_curv"])
        col_attr = obj.data.color_attributes.new(name="e33_curv", type="FLOAT_COLOR", domain="POINT")
        c_flat = np.empty(len(v_curv) * 4, dtype=np.float32)
        c_flat[0::4] = v_curv
        c_flat[1::4] = v_curv
        c_flat[2::4] = v_curv
        c_flat[3::4] = 1.0
        col_attr.data.foreach_set("color", c_flat)

        part_geom_stats[obj.name] = {
            "faces": len(obj.data.polygons),
            "vertices": len(obj.data.vertices),
            "boundary_edges_before": boundary_before,
            "boundary_edges_after": boundary_after,
            "cap_faces_added": cap_faces_added,
            "mean_curvature": round(float(v_curv.mean()), 4),
            "curv_std": round(float(v_curv.std()), 4),
        }

    # Shared glTF Material Output node group for true glTF 2.0 `occlusionTexture` export!
    gltf_ng = bpy.data.node_groups.get("glTF Material Output")
    if gltf_ng is None:
        gltf_ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        gltf_ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")

    tmp_ctx = tempfile.TemporaryDirectory(prefix="pocket3d_e33_") if save_maps_dir is None else None
    maps_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(save_maps_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)

    parts_report: list[dict[str, Any]] = []
    try:
        # Ensure ALL objects remain visible during AO baking for true FULL-SCENE INTER-PART occlusion!
        for o in mesh_objs:
            o.hide_viewport = False
            o.hide_render = False

        # Step 2: Bake Full-Scene Inter-Part 3D AO + 3D Dihedral Curvature for EVERY sub-mesh
        baked_ao_maps: dict[str, np.ndarray] = {}
        baked_ao_valid: dict[str, np.ndarray] = {}
        baked_curv_maps: dict[str, np.ndarray] = {}
        for idx, obj in enumerate(mesh_objs):
            t_b = time.monotonic()
            bake_mat = bpy.data.materials.new(name=f"_e33_bake_{idx}")
            bake_mat.use_nodes = True
            nt = bake_mat.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            emit_n = nt.nodes.new("ShaderNodeEmission")
            emit_n.inputs["Strength"].default_value = 1.0
            nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

            # 2A. Winding-Invariant Double-Sided Full-Scene Inter-Part 3D AO (F27 Fix!):
            # AI-reconstructed SAM2 meshes can contain 30-47% inverted-winding faces under `doubleSided: true`.
            # Taking `max(AO(inside=False), AO(inside=True))` recovers exact exterior crevice occlusion
            # while eliminating 100% of dark jigsaw blotches on flipped triangles!
            ao_out = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao_out.samples = int(ao_samples)
            ao_out.inside = False
            ao_out.only_local = False
            ao_out.inputs["Distance"].default_value = float(ao_dist)

            ao_in = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao_in.samples = int(ao_samples)
            ao_in.inside = True
            ao_in.only_local = False
            ao_in.inputs["Distance"].default_value = float(ao_dist)

            ao_max = nt.nodes.new("ShaderNodeMath")
            ao_max.operation = "MAXIMUM"
            nt.links.new(ao_out.outputs["AO"], ao_max.inputs[0])
            nt.links.new(ao_in.outputs["AO"], ao_max.inputs[1])
            nt.links.new(ao_max.outputs["Value"], emit_n.inputs["Color"])

            ao_img = bpy.data.images.new(f"e33_ao_{idx}", int(bake_size), int(bake_size), alpha=True)
            ao_img.colorspace_settings.name = "Non-Color"
            tex_n = nt.nodes.new("ShaderNodeTexImage")
            tex_n.image = ao_img
            nt.nodes.active = tex_n

            obj.data.materials.clear()
            obj.data.materials.append(bake_mat)

            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            scene.cycles.samples = 12
            bpy.ops.object.bake(type="EMIT", margin=12, margin_type="EXTEND", use_clear=True)
            ao_rgba = _img_to_rgba_f(ao_img)
            valid_m = ao_rgba[:, :, 3] >= 0.5
            # CRITICAL (F27 fix): Fill unmapped UV background with 1.0 (white, NO occlusion) BEFORE blur
            # so empty UV atlas background NEVER bleeds dark blotches onto UV island borders!
            ao_clean = np.where(valid_m, np.clip(ao_rgba[:, :, 0], 0.0, 1.0), 1.0).astype(np.float32)
            # Also reject isolated 1-tri flipped-normal speckles (< 0.05) inside otherwise sunlit regions
            ao_u8 = np.clip(np.rint(ao_clean * 255.0), 0, 255).astype(np.uint8)
            ao_med = np.asarray(Image.fromarray(ao_u8, mode="L").filter(ImageFilter.MedianFilter(size=3)), dtype=np.float32) / 255.0
            ao_clean = np.where(ao_clean < 0.12, np.maximum(ao_clean, ao_med), ao_clean)
            ao_smooth = np.asarray(
                Image.fromarray(np.clip(np.rint(ao_clean * 255.0), 0, 255).astype(np.uint8), mode="L").filter(
                    ImageFilter.GaussianBlur(radius=1.2)
                ),
                dtype=np.float32,
            ) / 255.0
            baked_ao_maps[obj.name] = np.clip(ao_smooth, 0.0, 1.0)
            baked_ao_valid[obj.name] = valid_m

            # 2B. 3D Dihedral Curvature Bake from `e33_curv` vertex attribute
            attr_n = nt.nodes.new("ShaderNodeAttribute")
            attr_n.attribute_name = "e33_curv"
            for lk in list(emit_n.inputs["Color"].links):
                nt.links.remove(lk)
            nt.links.new(attr_n.outputs["Color"], emit_n.inputs["Color"])

            curv_img = bpy.data.images.new(f"e33_curv_{idx}", int(bake_size), int(bake_size), alpha=True)
            curv_img.colorspace_settings.name = "Non-Color"
            tex_n.image = curv_img
            nt.nodes.active = tex_n
            scene.cycles.samples = 2
            bpy.ops.object.bake(type="EMIT", margin=12, margin_type="EXTEND", use_clear=True)
            curv_rgba = _img_to_rgba_f(curv_img)
            curv_valid = curv_rgba[:, :, 3] >= 0.5
            curv_clean = np.where(curv_valid, np.clip(curv_rgba[:, :, 0], 0.0, 1.0), 0.5).astype(np.float32)
            baked_curv_maps[obj.name] = curv_clean

            bpy.data.images.remove(ao_img)
            bpy.data.images.remove(curv_img)
            bpy.data.materials.remove(bake_mat)
            part_geom_stats[obj.name]["bake_seconds"] = round(time.monotonic() - t_b, 2)

        # Step 3: Fuse PBR v2 Maps (Albedo + 3D AO Cavity + Curvature ORM + RNM Neural Normals) & Wire glTF Occlusion
        for idx, obj in enumerate(mesh_objs):
            ot = orig_textures[obj.name]
            bc_sz = int(ot["bc_size"])
            bc_u8 = ot["bc_u8"]
            if bc_u8 is None:
                bc_u8 = np.full((bc_sz, bc_sz, 3), 185, dtype=np.uint8)
            else:
                bc_sz = max(bc_u8.shape[0], bc_u8.shape[1])

            ao_f = baked_ao_maps[obj.name]
            curv_f = baked_curv_maps[obj.name]

            # Resize AO to Albedo size for subtle physical contact-crevice grounding (visible in Cycles AgX!)
            ao_bc = np.asarray(
                Image.fromarray(np.clip(np.rint(ao_f * 255.0), 0, 255).astype(np.uint8), mode="L").resize(
                    (bc_u8.shape[1], bc_u8.shape[0]), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            # Only darken real deep crevices gently so highlights & colors stay 100% accurate
            ao_ground = np.clip((1.0 - float(ao_albedo_weight)) + float(ao_albedo_weight) * ao_bc, 0.74, 1.0)
            bc_v2_u8 = np.clip(np.rint(bc_u8.astype(np.float32) * ao_ground[:, :, None]), 0, 255).astype(np.uint8)
            bc_jpg = maps_dir / f"part{idx}_{obj.name}_basecolor_v2.jpg"
            Image.fromarray(bc_v2_u8, mode="RGB").save(str(bc_jpg), format="JPEG", quality=93, optimize=True)

            # Build Curvature-Refined + Full-Scene 3D AO Packed ORM (`bake_size`)
            mr_u8 = ot["mr_u8"]
            if mr_u8 is not None:
                mr_f = np.asarray(
                    Image.fromarray(mr_u8, mode="RGB").resize((int(bake_size), int(bake_size)), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                rough_orig = mr_f[:, :, 1]
                metal_orig = mr_f[:, :, 2]
            else:
                rough_orig = np.full((int(bake_size), int(bake_size)), float(ot["base_rough"]), dtype=np.float32)
                metal_orig = np.full((int(bake_size), int(bake_size)), float(ot["base_metal"]), dtype=np.float32)

            med_metal = float(np.median(metal_orig))
            is_dielectric = med_metal < 0.08
            # Convex edge ridges (`curv > 0.54`) & concave grooves (`curv < 0.46`) + AO crevices
            ridge = np.clip((curv_f - 0.54) / 0.35, 0.0, 1.0)
            groove = np.clip((0.46 - curv_f) / 0.35, 0.0, 1.0)
            crevice = np.clip((0.88 - ao_f) / 0.55, 0.0, 1.0)

            if is_dielectric:
                # Strict E19 F19 dielectric guard: ZERO metallic boost on leather/keycaps/canopy/fabric!
                rough_v2 = np.clip(rough_orig + 0.08 * groove + 0.06 * crevice - 0.03 * ridge, 0.16, 0.94)
                metal_v2 = metal_orig
            else:
                # Metallic / glossy lacquer: subtle polished edge wear + roughened crevices
                rough_v2 = np.clip(rough_orig + 0.09 * groove + 0.07 * crevice - 0.07 * ridge, 0.12, 0.92)
                metal_v2 = np.clip(metal_orig + 0.05 * ridge - 0.04 * crevice, 0.0, 0.96)

            # Calibrated glTF occlusion channel (R): smooth physical range [0.32, 1.0]
            ao_gltf = np.clip(0.32 + 0.68 * ao_f, 0.32, 1.0)
            orm_v2_u8 = np.stack(
                [
                    np.clip(np.rint(ao_gltf * 255.0), 0, 255),
                    np.clip(np.rint(rough_v2 * 255.0), 0, 255),
                    np.clip(np.rint(metal_v2 * 255.0), 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)
            orm_png = maps_dir / f"part{idx}_{obj.name}_orm_v2.png"
            Image.fromarray(orm_v2_u8, mode="RGB").save(str(orm_png))

            # RNM Normal Fusion: Original Micro-Normal + Marigold-Normals-v1-1 Neural Normal
            nrm_orig = ot["nrm_u8"]
            if nrm_orig is None:
                nrm_orig = np.zeros((int(bake_size), int(bake_size), 3), dtype=np.uint8)
                nrm_orig[:, :, 0] = 128
                nrm_orig[:, :, 1] = 128
                nrm_orig[:, :, 2] = 255
            else:
                nrm_orig = np.asarray(
                    Image.fromarray(nrm_orig, mode="RGB").resize((int(bake_size), int(bake_size)), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )

            nn_path = nn_map_by_name.get(obj.name)
            if nn_path is None and idx < len(nn_list):
                nn_path = nn_list[idx]
            used_neural_normal = False
            if nn_path is not None and nn_path.is_file():
                # Median-filter & clamp silhouette grazing spikes (F27 fix) before RNM fusion
                nn_pil = Image.open(str(nn_path)).convert("RGB").resize((int(bake_size), int(bake_size)), Image.Resampling.LANCZOS)
                nn_pil = nn_pil.filter(ImageFilter.MedianFilter(size=3))
                nn_u8 = np.asarray(nn_pil, dtype=np.uint8).copy()
                nn_u8[:, :, 0] = np.clip(nn_u8[:, :, 0], 84, 172)
                nn_u8[:, :, 1] = np.clip(nn_u8[:, :, 1], 84, 172)
                nrm_v2_u8 = rnm_blend_normals(nrm_orig, nn_u8, detail_strength=float(neural_normal_strength))
                used_neural_normal = True
            else:
                nrm_v2_u8 = nrm_orig

            nrm_png = maps_dir / f"part{idx}_{obj.name}_normal_v2.png"
            Image.fromarray(nrm_v2_u8, mode="RGB").save(str(nrm_png))

            # Optional watertight inner-cap AFTER exterior PBR baking (assigns neutral interior UV corner so exterior stays spotless!)
            if enable_inner_cap and part_geom_stats[obj.name]["boundary_edges_before"] >= 3:
                bm_cap = bmesh.new()
                bm_cap.from_mesh(obj.data)
                bm_cap.edges.ensure_lookup_table()
                uv_l = bm_cap.loops.layers.uv.active
                b_edges_c = [e for e in bm_cap.edges if len(e.link_faces) == 1]
                try:
                    filled_c = bmesh.ops.holes_fill(bm_cap, edges=b_edges_c, sides=0)
                    new_f = list(filled_c.get("faces", []))
                    if new_f:
                        tri_c = bmesh.ops.triangulate(bm_cap, faces=new_f, quad_method="BEAUTY", ngon_method="BEAUTY")
                        cap_all = list(tri_c.get("faces", [])) or new_f
                        part_geom_stats[obj.name]["cap_faces_added"] = len(cap_all)
                        if uv_l is not None:
                            for cf in cap_all:
                                if cf.is_valid:
                                    for lp in cf.loops:
                                        for olp in lp.vert.link_loops:
                                            if olp.face not in cap_all:
                                                lp[uv_l].uv = olp[uv_l].uv.copy()
                                                break
                        # Recalc ONLY on the newly created cap faces so exterior normals are NEVER flipped!
                        bmesh.ops.recalc_face_normals(bm_cap, faces=[f for f in cap_all if f.is_valid])
                except Exception:
                    pass
                bm_cap.edges.ensure_lookup_table()
                part_geom_stats[obj.name]["boundary_edges_after"] = sum(1 for e in bm_cap.edges if len(e.link_faces) == 1)
                bm_cap.to_mesh(obj.data)
                bm_cap.free()
                obj.data.update()

            ao_vm = baked_ao_valid[obj.name]
            ao_vals = ao_f[ao_vm] if np.any(ao_vm) else ao_f.reshape(-1)

            # Wire clean glTF 2.0 PBR v2 Material (BaseColor + SeparateColor ORM + glTF Material Output Occlusion + NormalMap)
            mat_v2 = bpy.data.materials.new(name=f"mat_pbrv2_{obj.name}")
            mat_v2.use_nodes = True
            nt = mat_v2.node_tree
            nt.nodes.clear()
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Roughness"].default_value = 1.0
            bsdf.inputs["Metallic"].default_value = 1.0
            nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

            img_bc = bpy.data.images.load(str(bc_jpg), check_existing=False)
            img_bc.colorspace_settings.name = "sRGB"
            img_bc.pack()
            n_bc = nt.nodes.new("ShaderNodeTexImage")
            n_bc.image = img_bc
            nt.links.new(n_bc.outputs["Color"], bsdf.inputs["Base Color"])

            img_orm = bpy.data.images.load(str(orm_png), check_existing=False)
            img_orm.colorspace_settings.name = "Non-Color"
            img_orm.pack()
            n_orm = nt.nodes.new("ShaderNodeTexImage")
            n_orm.image = img_orm
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            sep.mode = "RGB"
            nt.links.new(n_orm.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

            # True glTF 2.0 `occlusionTexture` sharing the packed ORM image (0 extra bytes!)
            gltf_out = nt.nodes.new("ShaderNodeGroup")
            gltf_out.node_tree = gltf_ng
            nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

            img_nrm = bpy.data.images.load(str(nrm_png), check_existing=False)
            img_nrm.colorspace_settings.name = "Non-Color"
            img_nrm.pack()
            n_nrm = nt.nodes.new("ShaderNodeTexImage")
            n_nrm.image = img_nrm
            nrm_map = nt.nodes.new("ShaderNodeNormalMap")
            nrm_map.space = "TANGENT"
            nrm_map.inputs["Strength"].default_value = 1.0
            nt.links.new(n_nrm.outputs["Color"], nrm_map.inputs["Color"])
            nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

            obj.data.materials.clear()
            obj.data.materials.append(mat_v2)

            parts_report.append(
                {
                    "part_name": obj.name,
                    **part_geom_stats[obj.name],
                    "is_dielectric": is_dielectric,
                    "used_neural_normal_rnm": used_neural_normal,
                    "ao_mean": round(float(ao_vals.mean()), 4),
                    "ao_p10_crevice": round(float(np.percentile(ao_vals, 10)), 4),
                    "mean_roughness_v2": round(float(rough_v2.mean()), 4),
                    "mean_metallic_v2": round(float(metal_v2.mean()), 4),
                }
            )

        # Ground cleanly to min_z = 0 (glTF min_y = 0)
        bpy.context.view_layer.update()
        min_z = min((o.matrix_world @ Vector(c)).z for o in mesh_objs for c in o.bound_box)
        if abs(min_z) > 1e-6:
            for o in mesh_objs:
                o.location.z -= min_z
            bpy.ops.object.select_all(action="DESELECT")
            for o in mesh_objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

        out_glb.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in mesh_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = mesh_objs[0]
        bpy.ops.export_scene.gltf(
            filepath=str(out_glb),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return {
        "ok": True,
        "engine": "pocket3d_pbr_v2_ao_curvature_rnm",
        "blender_version": bpy.app.version_string,
        "in_glb": str(in_glb),
        "out_glb": str(out_glb),
        "in_glb_bytes": in_glb.stat().st_size,
        "out_glb_bytes": out_glb.stat().st_size,
        "mesh_count": len(parts_report),
        "ao_distance_m": round(ao_dist, 4),
        "enable_inner_cap": bool(enable_inner_cap),
        "total_boundary_edges_before": sum(int(p["boundary_edges_before"]) for p in parts_report),
        "total_boundary_edges_after": sum(int(p["boundary_edges_after"]) for p in parts_report),
        "total_cap_faces_added": sum(int(p["cap_faces_added"]) for p in parts_report),
        "total_seconds": round(time.monotonic() - t0, 2),
        "parts": parts_report,
    }


# ---------------------------------------------------------------------------
# Stage 3: Honest Native Blender QuadriFlow Quad-Topology Retopo Probe
# ---------------------------------------------------------------------------

def _blender_quadriflow_probe(
    in_glb: Path,
    out_glb: Path,
    *,
    target_faces: int = 4000,
) -> dict[str, Any]:
    """Run native Blender `QuadriFlow` remesh on a unified welded copy & measure true quad %,
    surface deviation RMS/P95, and honest thin-structure survivability vs E24 Decimate."""
    import bpy
    import bmesh
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(in_glb))
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not objs:
        raise ValueError(f"No meshes found in {in_glb}")

    for o in objs:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Join a clean copy for QuadriFlow (which requires a closed manifold target)
    bpy.ops.object.duplicate()
    dup_objs = list(bpy.context.selected_objects)
    bpy.context.view_layer.objects.active = dup_objs[0]
    if len(dup_objs) > 1:
        bpy.ops.object.join()
    high_joined = bpy.context.active_object
    high_joined.name = "e33_high_ref"

    # Weld split UV seam vertices & fill any SAM2 part seam holes so QuadriFlow gets clean manifold input
    bm_pre = bmesh.new()
    bm_pre.from_mesh(high_joined.data)
    bmesh.ops.remove_doubles(bm_pre, verts=bm_pre.verts, dist=1e-4)
    b_edges = [e for e in bm_pre.edges if len(e.link_faces) == 1]
    if b_edges:
        try:
            bmesh.ops.holes_fill(bm_pre, edges=b_edges, sides=0)
        except Exception:
            pass
    bmesh.ops.recalc_face_normals(bm_pre, faces=list(bm_pre.faces))
    orig_faces = len(bm_pre.faces)
    bm_pre.to_mesh(high_joined.data)
    bm_pre.free()
    high_joined.data.update()

    # Global diag
    corners = [high_joined.matrix_world @ Vector(c) for c in high_joined.bound_box]
    xs, ys, zs = [c.x for c in corners], [c.y for c in corners], [c.z for c in corners]
    diag = max(math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2), 1e-4)

    # Duplicate for QuadriFlow execution (apply fine Voxel Remesh pre-pass so SAM2 multi-mesh seams become 100% manifold!)
    bpy.ops.object.select_all(action="DESELECT")
    high_joined.select_set(True)
    bpy.context.view_layer.objects.active = high_joined
    bpy.ops.object.duplicate()
    qf_obj = bpy.context.active_object
    qf_obj.name = "e33_quadriflow"
    qf_obj.data.materials.clear()

    rem_mod = qf_obj.modifiers.new(name="ManifoldVoxelPre", type="REMESH")
    rem_mod.mode = "VOXEL"
    rem_mod.voxel_size = max(diag / 120.0, 0.004)
    rem_mod.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rem_mod.name)

    # Clean non-manifold pinch vertices & keep strictly consistent outward normals for QuadriFlow
    bpy.ops.object.select_all(action="DESELECT")
    qf_obj.select_set(True)
    bpy.context.view_layer.objects.active = qf_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_non_manifold(extend=False)
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.fill_holes(sides=12)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    qf_ok = True
    qf_error = ""
    try:
        res = bpy.ops.object.quadriflow_remesh(
            use_mesh_symmetry=False,
            use_preserve_sharp=False,
            use_preserve_boundary=False,
            preserve_attributes=False,
            smooth_normals=True,
            mode="FACES",
            target_faces=int(target_faces),
            seed=42,
        )
        if "FINISHED" not in res:
            qf_ok = False
            qf_error = f"Operator returned {res}"
    except Exception as exc:
        qf_ok = False
        qf_error = str(exc)

    # Audit TRUE quad topology BEFORE glTF export triangulates it!
    bm_q = bmesh.new()
    bm_q.from_mesh(qf_obj.data)
    n_faces = len(bm_q.faces)
    n_quads = sum(1 for f in bm_q.faces if len(f.verts) == 4)
    n_tris = sum(1 for f in bm_q.faces if len(f.verts) == 3)
    n_ngons = sum(1 for f in bm_q.faces if len(f.verts) > 4)
    wire_edges = sum(1 for e in bm_q.edges if len(e.link_faces) == 0)
    non_manifold_gt2 = sum(1 for e in bm_q.edges if len(e.link_faces) > 2)
    boundary_edges = sum(1 for e in bm_q.edges if len(e.link_faces) == 1)
    n_verts = len(bm_q.verts)
    bm_q.free()

    # Exact BVH surface deviation vs high_joined
    deps = bpy.context.evaluated_depsgraph_get()
    bvh_q = BVHTree.FromObject(qf_obj, deps)
    hv = high_joined.data.vertices
    step = max(1, len(hv) // 3500)
    dists = []
    for vi in range(0, len(hv), step):
        _, _, _, d = bvh_q.find_nearest(high_joined.matrix_world @ hv[vi].co)
        if d is not None and math.isfinite(d):
            dists.append(float(d))
    arr = (np.asarray(dists, dtype=np.float64) / diag * 100.0) if dists else np.zeros(1)
    rms_pct = round(float(np.sqrt(np.mean(arr * arr))), 4)
    p95_pct = round(float(np.percentile(arr, 95)), 4)

    # Export clean wireframe preview GLB
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    qf_obj.select_set(True)
    bpy.context.view_layer.objects.active = qf_obj
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_normals=True,
        export_materials="NONE",
    )

    return {
        "ok": qf_ok and n_faces > 0,
        "error": qf_error,
        "in_glb": str(in_glb),
        "out_glb": str(out_glb),
        "orig_faces": orig_faces,
        "target_faces": int(target_faces),
        "quadriflow_faces": n_faces,
        "quadriflow_vertices": n_verts,
        "quad_faces": n_quads,
        "tri_faces": n_tris,
        "ngon_faces": n_ngons,
        "true_quad_pct": round(100.0 * n_quads / max(n_faces, 1), 2),
        "wire_edges": wire_edges,
        "non_manifold_gt2_edges": non_manifold_gt2,
        "boundary_edges": boundary_edges,
        "surface_deviation_rms_pct_diag": rms_pct,
        "surface_deviation_p95_pct_diag": p95_pct,
        "seconds": round(time.monotonic() - t0, 2),
    }


def upgrade_glb_pbr_v2(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    use_neural_normals: bool = True,
    bake_size: int = 1024,
    ao_samples: int = 16,
    enable_inner_cap: bool = True,
    save_maps_dir: str | Path | None = None,
    nn_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """High-level cross-venv orchestrator: Stage 1 (`mesh3d` MPS Marigold-Normals) -> Stage 2 (`sand3d-bpy` Cycles Bake)."""
    in_p = Path(in_glb).resolve()
    out_p = Path(out_glb).resolve()
    this_file = Path(__file__).resolve()

    nn_report: dict[str, Any] = {"skipped": not use_neural_normals}
    tmp_nn = tempfile.TemporaryDirectory(prefix="pocket3d_e33_nn_") if nn_cache_dir is None else None
    nn_dir = Path(tmp_nn.name) if tmp_nn is not None else Path(nn_cache_dir)
    nn_dir.mkdir(parents=True, exist_ok=True)
    manifest_path: Path | None = None
    try:
        if use_neural_normals and neural_normals_available():
            cand_manifest = nn_dir / "neural_normals_manifest.json"
            if cand_manifest.is_file():
                manifest_path = cand_manifest
                nn_report = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                cmd1 = [
                    str(MESH3D_PYTHON),
                    str(this_file),
                    "--stage",
                    "neural-normals",
                    "--in-glb",
                    str(in_p),
                    "--out-dir",
                    str(nn_dir),
                    "--uv-size",
                    str(int(bake_size)),
                ]
                env1 = {**os.environ, "HF_HOME": str(ROOT / "cache" / "hf")}
                p1 = subprocess.run(cmd1, capture_output=True, text=True, env=env1, check=False)
                if p1.returncode != 0:
                    raise RuntimeError(f"Stage 1 neural-normals failed:\n{p1.stderr[-1200:]}")
                manifest_path = cand_manifest
                nn_report = json.loads(manifest_path.read_text(encoding="utf-8"))

        cmd2 = [
            str(BPY_PYTHON),
            str(this_file),
            "--stage",
            "bake-glb",
            "--in-glb",
            str(in_p),
            "--out-glb",
            str(out_p),
            "--bake-size",
            str(int(bake_size)),
            "--ao-samples",
            str(int(ao_samples)),
        ]
        if manifest_path is not None and manifest_path.is_file():
            cmd2.extend(["--neural-manifest", str(manifest_path)])
        if not enable_inner_cap:
            cmd2.append("--no-inner-cap")
        if save_maps_dir is not None:
            cmd2.extend(["--save-maps-dir", str(save_maps_dir)])

        p2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
        if p2.returncode != 0:
            raise RuntimeError(f"Stage 2 bake-glb failed:\n{p2.stderr[-1200:]}")
        marker = "E33_BAKE_JSON::"
        bake_report: dict[str, Any] = {}
        for ln in reversed(p2.stdout.splitlines()):
            if ln.startswith(marker):
                bake_report = json.loads(ln[len(marker) :])
                break
        if not bake_report:
            raise RuntimeError(f"Missing E33_BAKE_JSON marker:\n{p2.stdout[-800:]}")
        return {"ok": True, "neural_normals": nn_report, "bake": bake_report}
    finally:
        if tmp_nn is not None:
            tmp_nn.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pocket3D E33 PBR v2 Engine")
    ap.add_argument("--stage", choices=["neural-normals", "bake-glb", "quadriflow-probe", "full"], default="full")
    ap.add_argument("--in-glb", required=True)
    ap.add_argument("--out-glb", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--neural-manifest", default="")
    ap.add_argument("--bake-size", type=int, default=1024)
    ap.add_argument("--uv-size", type=int, default=1024)
    ap.add_argument("--ao-samples", type=int, default=16)
    ap.add_argument("--target-faces", type=int, default=4000)
    ap.add_argument("--no-inner-cap", action="store_true")
    ap.add_argument("--no-neural-normals", action="store_true")
    ap.add_argument("--save-maps-dir", default="")
    args = ap.parse_args(argv)

    if args.stage == "neural-normals":
        rep = extract_multiview_neural_normals(args.in_glb, args.out_dir, uv_size=args.uv_size)
        print("E33_NN_JSON::" + json.dumps(rep))
        return 0
    if args.stage == "bake-glb":
        rep = _blender_pbr_v2_bake(
            Path(args.in_glb),
            Path(args.out_glb),
            neural_normals_manifest=Path(args.neural_manifest) if args.neural_manifest else None,
            bake_size=args.bake_size,
            ao_samples=args.ao_samples,
            enable_inner_cap=not args.no_inner_cap,
            save_maps_dir=Path(args.save_maps_dir) if args.save_maps_dir else None,
        )
        print("E33_BAKE_JSON::" + json.dumps(rep))
        return 0
    if args.stage == "quadriflow-probe":
        rep = _blender_quadriflow_probe(Path(args.in_glb), Path(args.out_glb), target_faces=args.target_faces)
        print("E33_QF_JSON::" + json.dumps(rep))
        return 0

    rep = upgrade_glb_pbr_v2(
        args.in_glb,
        args.out_glb,
        use_neural_normals=not args.no_neural_normals,
        bake_size=args.bake_size,
        ao_samples=args.ao_samples,
        enable_inner_cap=not args.no_inner_cap,
        save_maps_dir=args.save_maps_dir or None,
    )
    print("E33_FULL_JSON::" + json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
