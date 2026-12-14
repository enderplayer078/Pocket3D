"""Hybrid 3D Geometry + Color Transfer for MacBook Air M4 16 GB.

Combines the best of both local MPS mesh engines:
  - Target Geometry: Hunyuan3D-2mini-turbo (razor-sharp, watertight, zero specular holes!)
  - Source Color:    TripoSR (360-degree vertex-colored 3D mesh from the same 3D-shaded image!)

Aligns source & target meshes in normalized unit space across canonical 90-deg Z rotations
(picking minimum bidirectional Chamfer distance) and transfers inverse-distance weighted
k-NN RGB vertex colors onto the sharp Hunyuan3D mesh in <1 second via scipy.spatial.cKDTree.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _extract_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not meshes:
            raise ValueError(f"No valid mesh geometry in {path}")
        return trimesh.util.concatenate(meshes)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    raise ValueError(f"Unsupported mesh type in {path}: {type(loaded)}")


def _normalize_verts(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    center = (mins + maxs) * 0.5
    scale = float(max((maxs - mins).max(), 1e-6))
    return (verts - center) / scale, center, scale


def _rot_y(verts: np.ndarray, deg: float) -> np.ndarray:
    """Rotate around glTF UP axis (+Y) so top stays top and bottom stays bottom."""
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.ascontiguousarray(verts) @ r.T


def _extract_vertex_rgb(mesh: trimesh.Trimesh) -> np.ndarray:
    vis = mesh.visual
    if getattr(vis, "kind", None) == "vertex" and vis.vertex_colors is not None and len(vis.vertex_colors) == len(mesh.vertices):
        vc = np.asarray(vis.vertex_colors, dtype=np.float32)
        return vc[:, :3]
    try:
        cv = vis.to_color()
        vc = np.asarray(cv.vertex_colors, dtype=np.float32)
        if len(vc) == len(mesh.vertices):
            return vc[:, :3]
    except Exception:
        pass
    raise ValueError("Source color mesh does not contain vertex colors.")


def transfer_color_to_sharp_mesh(
    sharp_glb: Path,
    color_glb: Path,
    out_glb: Path,
    *,
    k_neighbors: int = 7,
) -> dict[str, Any]:
    """Transfer 3D vertex colors from TripoSR mesh onto Hunyuan3D sharp watertight mesh."""
    t0 = time.monotonic()
    tgt = _extract_trimesh(sharp_glb)
    src = _extract_trimesh(color_glb)
    src_rgb = _extract_vertex_rgb(src)

    tgt_n, _, _ = _normalize_verts(np.asarray(tgt.vertices, dtype=np.float64))
    src_n, _, _ = _normalize_verts(np.asarray(src.vertices, dtype=np.float64))

    # Both TripoSR and Hunyuan3D-2mini reconstruct from the exact same front camera view (+Y up).
    # Search fine yaw angles in [-60, +60] deg (5-deg steps) using position + normal similarity
    # so front details (like a Pokéball button or guitar headstock) snap cleanly onto each other!
    rng = np.random.default_rng(42)
    t_idx = rng.choice(len(tgt_n), min(4000, len(tgt_n)), replace=False)
    s_idx = rng.choice(len(src_n), min(4000, len(src_n)), replace=False)
    t_sub = tgt_n[t_idx]
    s_sub = src_n[s_idx]
    t_norm = np.asarray(tgt.vertex_normals, dtype=np.float64)[t_idx]
    s_norm = np.asarray(src.vertex_normals, dtype=np.float64)[s_idx]
    # Combine 3D position + 0.15 * normal for feature-sensitive alignment
    t_feat = np.hstack([t_sub, 0.12 * t_norm])
    t_tree = cKDTree(t_feat)

    best_deg = 0.0
    best_cd = float("inf")
    for deg in range(-60, 65, 5):
        s_rot = _rot_y(s_sub, float(deg))
        sn_rot = _rot_y(s_norm, float(deg))
        s_feat = np.hstack([s_rot, 0.12 * sn_rot])
        s_tree = cKDTree(s_feat)
        d1, _ = s_tree.query(t_feat, k=1)
        d2, _ = t_tree.query(s_feat, k=1)
        # Gentle prior toward canonical front alignment (0 deg) when geometry is nearly spherical
        cd = float(d1.mean() + d2.mean()) + 0.00015 * abs(deg)
        if cd < best_cd:
            best_cd = cd
            best_deg = float(deg)

    src_aligned = _rot_y(src_n, best_deg)

    # Filter out detached floating TripoSR specular fragments (keep only largest connected component!)
    comps = src.split(only_watertight=False)
    if len(comps) > 1:
        # Map vertex indices of largest connected component cleanly via KDTree on original src vertices
        largest = max(comps, key=lambda c: len(c.vertices))
        lc_n = (np.asarray(largest.vertices, dtype=np.float64) - (src.vertices.min(axis=0) + src.vertices.max(axis=0)) * 0.5) / max((src.vertices.max(axis=0) - src.vertices.min(axis=0)).max(), 1e-6)
        lc_tree = cKDTree(lc_n)
        d_comp, _ = lc_tree.query(src_n, k=1)
        keep_mask = d_comp < 1e-3
    else:
        keep_mask = np.ones(len(src_aligned), dtype=bool)

    if keep_mask.sum() < max(500, len(src_aligned) // 4):
        keep_mask = np.ones(len(src_aligned), dtype=bool)

    src_clean = src_aligned[keep_mask]
    rgb_clean = src_rgb[keep_mask]

    # Inverse-distance weighted k-NN RGB transfer onto every vertex of the sharp Hunyuan3D mesh
    s_tree_full = cKDTree(src_clean)
    k = min(k_neighbors, len(src_clean))
    dists, idxs = s_tree_full.query(tgt_n, k=k, workers=-1)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    weights = 1.0 / (dists + 1e-4)
    weights /= weights.sum(axis=1, keepdims=True)
    transferred_rgb = (rgb_clean[idxs] * weights[:, :, None]).sum(axis=1)
    transferred_rgb = np.clip(np.rint(transferred_rgb), 0, 255).astype(np.uint8)
    rgba = np.concatenate([transferred_rgb, np.full((len(transferred_rgb), 1), 255, dtype=np.uint8)], axis=1)

    tgt.visual = trimesh.visual.ColorVisuals(mesh=tgt, vertex_colors=rgba)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    tgt.export(str(out_glb))

    ext = [round(float(x) * 1000.0, 1) for x in tgt.extents] if tgt.extents is not None else [0.0, 0.0, 0.0]
    return {
        "ok": True,
        "engine": "hybrid_hunyuan_color",
        "best_align_deg": best_deg,
        "chamfer_norm": round(best_cd, 5),
        "transfer_seconds": round(time.monotonic() - t0, 2),
        "has_vertex_color": True,
        "glb_path": str(out_glb),
        "glb_bytes": out_glb.stat().st_size,
        "mesh_count": 1,
        "vertices": len(tgt.vertices),
        "faces": len(tgt.faces),
        "extents_mm": ext,
        "watertight": bool(tgt.is_watertight),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharp-glb", type=Path, required=True)
    ap.add_argument("--color-glb", type=Path, required=True)
    ap.add_argument("--out-glb", type=Path, required=True)
    ap.add_argument("--k", type=int, default=7)
    args = ap.parse_args()
    res = transfer_color_to_sharp_mesh(args.sharp_glb, args.color_glb, args.out_glb, k_neighbors=args.k)
    print("__COLOR_TRANSFER__" + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
