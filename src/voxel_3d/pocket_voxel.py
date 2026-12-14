"""PocketVoxel v7 — Resolution-Independent Primitive-to-Voxel 3D Engine (32^3 -> 64^3 -> 128^3 -> 256^3+).

Academic Attribution & Foundations (see docs/REFERENCES_AND_CREDITS.md for full BibTeX):
  - SuperDec (Fedele et al., ICCV 2025 Oral, MIT): Superquadric primitive decomposition.
  - SuperFit (Ganeshan et al., CVPR 2026 Oral): Tapered/bent frustum (SuperFrustum) conceptual design.
  - PrimitiveAnything (Ye et al., SIGGRAPH 2025): Ambiguity-free canonical primitive parameterization.
  - BrickGPT (Pun et al., ICCV 2025 Best Paper / Marr Prize, MIT): Verified connected block assembly.
  - Analytic SDF Foundations (Inigo Quilez & Leonard Ritter / Paniq): Rounded box, capsule & tapered SDFs.
  - Sparse Exposed-Face Culling + 2D Greedy Quad Meshing (inspired by MagicaVoxel / navis-org/sparse-cubes).

Clean-room NumPy implementation engineered for MacBook Air M4 16 GB (100% local CPU, zero CUDA):
  - Decouples LLM code length (~12-35 primitive calls, ~350-700 tokens) from output voxel resolution.
  - Rasterizes analytic primitives directly onto a uint8 palette grid at ANY resolution (32/64/128/256/384).
  - Tracks per-voxel primitive provenance (`part_grid`) for BrickGPT-style floating-part diagnostics & rollback.
  - Extracts ONLY exposed surface faces + 2D Greedy Quad Merging + glTF 2.0 Linear RGB vertex colors.
"""
from __future__ import annotations

import ast
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    h = str(hx).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (180, 180, 180)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (180, 180, 180)


def _rot_inv_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    ax, ay, az = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    R = rz @ ry @ rx
    return R.T  # inverse rotation


@dataclass
class PrimitiveCallRecord:
    idx: int
    kind: str
    center: tuple[float, float, float]
    color: str
    mode: str
    sym: bool
    voxels_written: int = 0


class VoxelCanvas:
    """Resolution-independent 3D Voxel Canvas in ambiguity-free canonical coordinates:
      - X in [-1.0, +1.0] (LEFT -> RIGHT; sym=True mirrors X -> -X automatically!)
      - Y in [-1.0, +1.0] (FRONT = -Y facing camera, BACK = +Y)
      - Z in [ 0.0,  2.0] (BOTTOM rests cleanly on Z = 0, TOP at Z = 2.0)
    """

    def __init__(self, res: int = 64, track_parts: bool = False) -> None:
        self.res = int(res)
        # uint8 palette index grid (0 = empty, 1..255 = palette colors):
        # 64^3 = 0.26 MB, 128^3 = 2.1 MB, 256^3 = 16.8 MB, 384^3 = 56.6 MB
        self.grid = np.zeros((self.res, self.res, self.res), dtype=np.uint8)
        self.track_parts = bool(track_parts)
        self.part_grid = np.zeros((self.res, self.res, self.res), dtype=np.uint16) if self.track_parts else None
        self.palette: list[tuple[int, int, int]] = [(0, 0, 0)]  # idx 0 = empty
        self._col_map: dict[tuple[int, int, int], int] = {}
        self.calls: list[PrimitiveCallRecord] = []

    def _color_id(self, color: str | tuple[int, int, int]) -> int:
        rgb = _hex_to_rgb(color) if isinstance(color, str) else tuple(int(c) for c in color[:3])
        cid = self._col_map.get(rgb)
        if cid is None:
            if len(self.palette) >= 255:
                arr = np.asarray(self.palette[1:], dtype=np.float32)
                cid = 1 + int(np.argmin(np.linalg.norm(arr - np.asarray(rgb, dtype=np.float32), axis=1)))
            else:
                cid = len(self.palette)
                self.palette.append(rgb)
                self._col_map[rgb] = cid
        return cid

    def _begin_call(self, kind: str, center: tuple[float, float, float], color: str, mode: str, sym: bool) -> PrimitiveCallRecord:
        if len(self.calls) >= 120:
            raise ValueError("Exceeded max 120 primitive calls per PocketVoxel script (loop guard)")
        rec = PrimitiveCallRecord(
            idx=len(self.calls) + 1,
            kind=kind,
            center=(float(center[0]), float(center[1]), float(center[2])),
            color=str(color),
            mode=str(mode),
            sym=bool(sym),
            voxels_written=0,
        )
        self.calls.append(rec)
        return rec

    def _apply_mask(self, si: slice, sj: slice, sk: slice, inside: np.ndarray, cid: int, mode: str, rec: PrimitiveCallRecord) -> None:
        sub = self.grid[si, sj, sk]
        if mode == "paint":
            m = inside & (sub > 0)
            sub[m] = cid
            rec.voxels_written += int(m.sum())
        elif mode == "cut":
            sub[inside] = 0
            if self.part_grid is not None:
                self.part_grid[si, sj, sk][inside] = 0
            rec.voxels_written += int(inside.sum())
        else:
            sub[inside] = cid
            if self.part_grid is not None:
                self.part_grid[si, sj, sk][inside] = min(rec.idx, 65535)
            rec.voxels_written += int(inside.sum())

    def _bbox_slices(
        self, c: tuple[float, float, float], half_ext: tuple[float, float, float]
    ) -> tuple[slice, slice, slice, np.ndarray, np.ndarray, np.ndarray] | None:
        """Return tight grid slices & world voxel-center coordinates for a primitive's AABB."""
        R = self.res
        cx, cy, cz = c
        hx, hy, hz = half_ext
        i0 = max(0, int(math.floor((cx - hx + 1.0) * 0.5 * R)))
        i1 = min(R, int(math.ceil((cx + hx + 1.0) * 0.5 * R)) + 1)
        j0 = max(0, int(math.floor((cy - hy + 1.0) * 0.5 * R)))
        j1 = min(R, int(math.ceil((cy + hy + 1.0) * 0.5 * R)) + 1)
        k0 = max(0, int(math.floor((cz - hz) * 0.5 * R)))
        k1 = min(R, int(math.ceil((cz + hz) * 0.5 * R)) + 1)
        if i0 >= i1 or j0 >= j1 or k0 >= k1:
            return None
        xs = ((np.arange(i0, i1, dtype=np.float32) + 0.5) / R) * 2.0 - 1.0
        ys = ((np.arange(j0, j1, dtype=np.float32) + 0.5) / R) * 2.0 - 1.0
        zs = ((np.arange(k0, k1, dtype=np.float32) + 0.5) / R) * 2.0
        return slice(i0, i1), slice(j0, j1), slice(k0, k1), xs, ys, zs

    def _mirror_pairs(
        self, center: tuple[float, float, float], rot: tuple[float, float, float], sym: bool
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
        pairs = [((float(center[0]), float(center[1]), float(center[2])), (float(rot[0]), float(rot[1]), float(rot[2])))]
        if sym and abs(float(center[0])) > 1e-4:
            pairs.append(((-float(center[0]), float(center[1]), float(center[2])), (float(rot[0]), -float(rot[1]), -float(rot[2]))))
        return pairs

    # ------------------------------------------------------------------
    # Universal Analytic Primitives (SuperDec + SuperFit + PrimitiveAnything)
    # ------------------------------------------------------------------

    def superquadric(
        self,
        center: tuple[float, float, float],
        radii: tuple[float, float, float],
        color: str,
        *,
        e1: float = 1.0,
        e2: float = 1.0,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
        _kind: str = "superquadric",
    ) -> None:
        """Universal analytic superquadric (SuperDec, ICCV 2025 Oral):
          e1=1, e2=1 -> sphere/ellipsoid; e1=0.15, e2=0.15 -> rounded box;
          e1=0.12, e2=1.0 -> cylinder; e1=2.0, e2=2.0 -> octahedron/diamond.
        """
        rec = self._begin_call(_kind, center, color, mode, sym)
        cid = 0 if mode == "cut" else self._color_id(color)
        rx_a, ry_a, rz_a = max(float(radii[0]), 1e-4), max(float(radii[1]), 1e-4), max(float(radii[2]), 1e-4)
        e1 = float(np.clip(e1, 0.08, 2.5))
        e2 = float(np.clip(e2, 0.08, 2.5))
        p1 = 2.0 / e1
        p2 = 2.0 / e2

        for c_i, r_i in self._mirror_pairs(center, rot, sym):
            has_rot = any(abs(a) > 1e-3 for a in r_i)
            rad_bound = math.sqrt(rx_a * rx_a + ry_a * ry_a + rz_a * rz_a) if has_rot else max(rx_a, ry_a, rz_a)
            he = (rad_bound, rad_bound, rad_bound) if has_rot else (rx_a, ry_a, rz_a)
            bb = self._bbox_slices(c_i, he)
            if bb is None:
                continue
            si, sj, sk, xs, ys, zs = bb
            dx = xs[:, None, None] - c_i[0]
            dy = ys[None, :, None] - c_i[1]
            dz = zs[None, None, :] - c_i[2]
            if has_rot:
                Rinv = _rot_inv_matrix(*r_i)
                lx = Rinv[0, 0] * dx + Rinv[0, 1] * dy + Rinv[0, 2] * dz
                ly = Rinv[1, 0] * dx + Rinv[1, 1] * dy + Rinv[1, 2] * dz
                lz = Rinv[2, 0] * dx + Rinv[2, 1] * dy + Rinv[2, 2] * dz
            else:
                lx, ly, lz = dx, dy, dz

            ax = np.abs(lx / rx_a)
            ay = np.abs(ly / ry_a)
            az = np.abs(lz / rz_a)
            if abs(e1 - e2) < 1e-3 and abs(e1 - 1.0) < 1e-3:
                inside = (ax * ax + ay * ay + az * az) <= 1.0
            else:
                ax_c = np.minimum(ax, 2.0)
                ay_c = np.minimum(ay, 2.0)
                az_c = np.minimum(az, 2.0)
                xy_term = np.power(np.power(ax_c, p2) + np.power(ay_c, p2), e2 / e1)
                val = xy_term + np.power(az_c, p1)
                inside = (ax <= 1.02) & (ay <= 1.02) & (az <= 1.02) & (val <= 1.0)
            self._apply_mask(si, sj, sk, inside, cid, mode, rec)

    def superfrustum(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: str,
        *,
        roundness: float = 0.25,
        taper: float = 1.0,
        bend: float = 0.0,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        """Clean-room analytic Tapered & Curved Frustum inspired by SuperFit (CVPR 2026 Oral)
        and Inigo Quilez / Paniq analytic SDF primitives.
          - size = (sx, sy, sz) full extents along local X, Y, Z.
          - roundness in [0.0, 1.0]: 0.0 = sharp rectangular cross-section, 1.0 = circular/elliptical.
          - taper in [0.05, 2.0]: scale ratio of top (+Z) relative to bottom (-Z); 1.0 = straight, 0.1 = cone/horn.
          - bend in [-1.0, 1.0]: smooth quadratic curvature deflection along local +X across Z (for necks/tails/limbs/wings).
        """
        rec = self._begin_call("superfrustum", center, color, mode, sym)
        cid = 0 if mode == "cut" else self._color_id(color)
        hx = max(float(size[0]) * 0.5, 1e-4)
        hy = max(float(size[1]) * 0.5, 1e-4)
        hz = max(float(size[2]) * 0.5, 1e-4)
        roundness = float(np.clip(roundness, 0.0, 1.0))
        taper = float(np.clip(taper, 0.05, 2.5))
        bend = float(np.clip(bend, -1.2, 1.2))
        max_scale = max(1.0, taper)
        bend_amp = abs(bend) * hz * 0.65

        for idx_pair, (c_i, r_i) in enumerate(self._mirror_pairs(center, rot, sym)):
            bend_i = -bend if (idx_pair == 1 and sym) else bend
            has_rot = any(abs(a) > 1e-3 for a in r_i)
            hx_b = hx * max_scale + bend_amp
            hy_b = hy * max_scale
            if has_rot:
                rb = math.sqrt(hx_b * hx_b + hy_b * hy_b + hz * hz)
                he = (rb, rb, rb)
            else:
                he = (hx_b, hy_b, hz)
            bb = self._bbox_slices(c_i, he)
            if bb is None:
                continue
            si, sj, sk, xs, ys, zs = bb
            dx = xs[:, None, None] - c_i[0]
            dy = ys[None, :, None] - c_i[1]
            dz = zs[None, None, :] - c_i[2]
            if has_rot:
                Rinv = _rot_inv_matrix(*r_i)
                lx = Rinv[0, 0] * dx + Rinv[0, 1] * dy + Rinv[0, 2] * dz
                ly = Rinv[1, 0] * dx + Rinv[1, 1] * dy + Rinv[1, 2] * dz
                lz = Rinv[2, 0] * dx + Rinv[2, 1] * dy + Rinv[2, 2] * dz
            else:
                lx, ly, lz = dx, dy, dz

            # Normalized height u in [-1, 1], t in [0, 1] from bottom to top
            u = lz / hz
            t = 0.5 * (u + 1.0)
            s_z = np.maximum(1.0 * (1.0 - t) + taper * t, 1e-4)

            # Smooth parabolic centerline bend along X
            if abs(bend_i) > 1e-4:
                lx_b = lx - bend_i * hz * 0.5 * (u * u - 1.0 / 3.0)
            else:
                lx_b = lx

            # 2D rounded-rectangle SDF at each Z slice (Inigo Quilez sdRoundedBox 2D)
            bx = hx * s_z
            by = hy * s_z
            r_corner = roundness * np.minimum(bx, by)
            qx = np.abs(lx_b) - (bx - r_corner)
            qy = np.abs(ly) - (by - r_corner)
            d2d = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2) + np.minimum(np.maximum(qx, qy), 0.0) - r_corner
            inside = (np.abs(lz) <= hz) & (d2d <= 0.0)
            self._apply_mask(si, sj, sk, inside, cid, mode, rec)

    def sphere(self, center: tuple[float, float, float], r: float, color: str, *, sym: bool = False, mode: str = "add") -> None:
        self.superquadric(center, (r, r, r), color, e1=1.0, e2=1.0, sym=sym, mode=mode, _kind="sphere")

    def ellipsoid(
        self,
        center: tuple[float, float, float],
        radii: tuple[float, float, float],
        color: str,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        self.superquadric(center, radii, color, e1=1.0, e2=1.0, rot=rot, sym=sym, mode=mode, _kind="ellipsoid")

    def box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: str,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
        roundness: float = 0.12,
    ) -> None:
        self.superquadric(
            center,
            (size[0] * 0.5, size[1] * 0.5, size[2] * 0.5),
            color,
            e1=roundness,
            e2=roundness,
            rot=rot,
            sym=sym,
            mode=mode,
            _kind="box",
        )

    def cyl(
        self,
        center: tuple[float, float, float],
        r: float,
        h: float,
        color: str,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        self.superquadric(center, (r, r, h * 0.5), color, e1=0.10, e2=1.0, rot=rot, sym=sym, mode=mode, _kind="cyl")

    def cone(
        self,
        base_center: tuple[float, float, float],
        r_bot: float,
        r_top: float,
        h: float,
        color: str,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        """Tapered frustum / cone resting on base_center and extending +h along local Z."""
        rec = self._begin_call("cone", base_center, color, mode, sym)
        cid = 0 if mode == "cut" else self._color_id(color)
        rmax = max(float(r_bot), float(r_top), 1e-4)
        h = max(float(h), 1e-4)
        for c_i, r_i in self._mirror_pairs(base_center, rot, sym):
            has_rot = any(abs(a) > 1e-3 for a in r_i)
            mid = (c_i[0], c_i[1], c_i[2] + 0.5 * h)
            rad_b = math.sqrt(rmax * rmax + (0.5 * h) ** 2) + rmax * 0.2
            he = (rad_b, rad_b, rad_b) if has_rot else (rmax, rmax, 0.5 * h)
            bb = self._bbox_slices(mid, he)
            if bb is None:
                continue
            si, sj, sk, xs, ys, zs = bb
            dx = xs[:, None, None] - c_i[0]
            dy = ys[None, :, None] - c_i[1]
            dz = zs[None, None, :] - c_i[2]
            if has_rot:
                Rinv = _rot_inv_matrix(*r_i)
                lx = Rinv[0, 0] * dx + Rinv[0, 1] * dy + Rinv[0, 2] * dz
                ly = Rinv[1, 0] * dx + Rinv[1, 1] * dy + Rinv[1, 2] * dz
                lz = Rinv[2, 0] * dx + Rinv[2, 1] * dy + Rinv[2, 2] * dz
            else:
                lx, ly, lz = dx, dy, dz
            t = np.clip(lz / h, 0.0, 1.0)
            rad_z = float(r_bot) * (1.0 - t) + float(r_top) * t
            inside = (lz >= 0.0) & (lz <= h) & ((lx * lx + ly * ly) <= (rad_z * rad_z))
            self._apply_mask(si, sj, sk, inside, cid, mode, rec)

    def torus(
        self,
        center: tuple[float, float, float],
        r_major: float,
        r_minor: float,
        color: str,
        *,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        """Analytic torus (for wheels, rims, halos, handles, bezels, donuts)."""
        rec = self._begin_call("torus", center, color, mode, sym)
        cid = 0 if mode == "cut" else self._color_id(color)
        R_maj = max(float(r_major), 1e-4)
        R_min = max(float(r_minor), 1e-4)
        for c_i, r_i in self._mirror_pairs(center, rot, sym):
            has_rot = any(abs(a) > 1e-3 for a in r_i)
            outer = R_maj + R_min
            he = (outer, outer, outer) if has_rot else (outer, outer, R_min)
            bb = self._bbox_slices(c_i, he)
            if bb is None:
                continue
            si, sj, sk, xs, ys, zs = bb
            dx = xs[:, None, None] - c_i[0]
            dy = ys[None, :, None] - c_i[1]
            dz = zs[None, None, :] - c_i[2]
            if has_rot:
                Rinv = _rot_inv_matrix(*r_i)
                lx = Rinv[0, 0] * dx + Rinv[0, 1] * dy + Rinv[0, 2] * dz
                ly = Rinv[1, 0] * dx + Rinv[1, 1] * dy + Rinv[1, 2] * dz
                lz = Rinv[2, 0] * dx + Rinv[2, 1] * dy + Rinv[2, 2] * dz
            else:
                lx, ly, lz = dx, dy, dz
            q = np.sqrt(lx * lx + ly * ly) - R_maj
            inside = (q * q + lz * lz) <= (R_min * R_min)
            self._apply_mask(si, sj, sk, inside, cid, mode, rec)

    def tube(
        self,
        points: list[tuple[float, float, float]],
        r: float,
        color: str,
        *,
        sym: bool = False,
        mode: str = "add",
    ) -> None:
        """Smooth rounded capsule chain along 3D polyline (tails, handles, legs, arches, logos)."""
        if not points or len(points) < 2:
            return
        mid0 = points[0]
        rec = self._begin_call("tube", mid0, color, mode, sym)
        cid = 0 if mode == "cut" else self._color_id(color)
        r = max(float(r), 1e-4)
        polylines = [points]
        if sym:
            polylines.append([(-float(p[0]), float(p[1]), float(p[2])) for p in points])
        for pts in polylines:
            for a, b in zip(pts[:-1], pts[1:]):
                p0 = np.array(a, dtype=np.float32)
                p1 = np.array(b, dtype=np.float32)
                mid = tuple(((p0 + p1) * 0.5).tolist())
                he = tuple((np.abs(p1 - p0) * 0.5 + r).tolist())
                bb = self._bbox_slices(mid, he)
                if bb is None:
                    continue
                si, sj, sk, xs, ys, zs = bb
                ab = p1 - p0
                ab2 = max(float(np.dot(ab, ab)), 1e-8)
                px = xs[:, None, None] - p0[0]
                py = ys[None, :, None] - p0[1]
                pz = zs[None, None, :] - p0[2]
                t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / ab2, 0.0, 1.0)
                ex = px - t * ab[0]
                ey = py - t * ab[1]
                ez = pz - t * ab[2]
                inside = (ex * ex + ey * ey + ez * ez) <= (r * r)
                self._apply_mask(si, sj, sk, inside, cid, mode, rec)

    # ------------------------------------------------------------------
    # Sparse Exposed-Face Culling + 2D Greedy Quad Meshing -> PBR glTF
    # ------------------------------------------------------------------

    def to_culled_greedy_trimesh(self, scale_m: float = 0.35) -> tuple[trimesh.Trimesh, dict[str, Any]]:
        """Extract ONLY exposed surface faces via vectorized 6-neighbor culling + 2D Greedy Quad Merging.
        Converts sRGB palette colors -> glTF 2.0 Linear RGB to eliminate double-gamma washout.
        """
        t0 = time.monotonic()
        g = self.grid
        R = self.res
        step = scale_m / float(R)
        occ = g > 0
        n_voxels = int(occ.sum())
        if n_voxels == 0:
            raise ValueError("Empty voxel canvas!")

        verts_list: list[np.ndarray] = []
        faces_list: list[np.ndarray] = []
        colors_list: list[np.ndarray] = []
        v_offset = 0

        pal_srgb = np.asarray(self.palette, dtype=np.float32) / 255.0
        pal_lin = np.where(pal_srgb <= 0.04045, pal_srgb / 12.92, np.power((pal_srgb + 0.055) / 1.055, 2.4))
        pal_arr = np.clip(np.rint(pal_lin * 255.0), 0, 255).astype(np.uint8)

        pad = np.pad(g, 1, mode="constant", constant_values=0)

        for axis in (0, 1, 2):
            for sign in (-1, +1):
                if axis == 0:
                    nb = pad[1 + sign : R + 1 + sign, 1 : R + 1, 1 : R + 1]
                elif axis == 1:
                    nb = pad[1 : R + 1, 1 + sign : R + 1 + sign, 1 : R + 1]
                else:
                    nb = pad[1 : R + 1, 1 : R + 1, 1 + sign : R + 1 + sign]
                exposed = np.where((g > 0) & (nb == 0), g, 0)
                if not np.any(exposed):
                    continue

                if axis == 0:
                    active_layers = np.where(exposed.any(axis=(1, 2)))[0]
                elif axis == 1:
                    active_layers = np.where(exposed.any(axis=(0, 2)))[0]
                else:
                    active_layers = np.where(exposed.any(axis=(0, 1)))[0]

                quads_u0, quads_v0, quads_du, quads_dv, quads_w, quads_c = [], [], [], [], [], []
                for layer in active_layers:
                    if axis == 0:
                        sl = exposed[layer, :, :]
                    elif axis == 1:
                        sl = exposed[:, layer, :]
                    else:
                        sl = exposed[:, :, layer]
                    us, vs = np.where(sl > 0)
                    u_min, u_max = int(us.min()), int(us.max()) + 1
                    v_min, v_max = int(vs.min()), int(vs.max()) + 1
                    sub = sl[u_min:u_max, v_min:v_max].copy()
                    nu, nv = sub.shape
                    for u in range(nu):
                        row = sub[u]
                        if not np.any(row):
                            continue
                        v = 0
                        while v < nv:
                            c = int(row[v])
                            if c == 0:
                                v += 1
                                continue
                            dv = 1
                            while v + dv < nv and row[v + dv] == c:
                                dv += 1
                            du = 1
                            while u + du < nu and np.all(sub[u + du, v : v + dv] == c):
                                du += 1
                            sub[u : u + du, v : v + dv] = 0
                            quads_u0.append(u + u_min)
                            quads_v0.append(v + v_min)
                            quads_du.append(du)
                            quads_dv.append(dv)
                            quads_w.append(int(layer) + (1 if sign > 0 else 0))
                            quads_c.append(c)
                            v += dv

                if not quads_c:
                    continue
                nq = len(quads_c)
                u0 = np.asarray(quads_u0, dtype=np.float32) * step
                v0 = np.asarray(quads_v0, dtype=np.float32) * step
                u1 = (np.asarray(quads_u0, dtype=np.float32) + np.asarray(quads_du, dtype=np.float32)) * step
                v1 = (np.asarray(quads_v0, dtype=np.float32) + np.asarray(quads_dv, dtype=np.float32)) * step
                w0 = np.asarray(quads_w, dtype=np.float32) * step

                q_verts = np.empty((nq, 4, 3), dtype=np.float32)
                if axis == 0:  # X face, u=Y, v=Z
                    if sign > 0:
                        q_verts[:, 0] = np.stack([w0, u0, v0], axis=1)
                        q_verts[:, 1] = np.stack([w0, u1, v0], axis=1)
                        q_verts[:, 2] = np.stack([w0, u1, v1], axis=1)
                        q_verts[:, 3] = np.stack([w0, u0, v1], axis=1)
                    else:
                        q_verts[:, 0] = np.stack([w0, u0, v0], axis=1)
                        q_verts[:, 1] = np.stack([w0, u0, v1], axis=1)
                        q_verts[:, 2] = np.stack([w0, u1, v1], axis=1)
                        q_verts[:, 3] = np.stack([w0, u1, v0], axis=1)
                elif axis == 1:  # Y face, u=X, v=Z
                    if sign > 0:
                        q_verts[:, 0] = np.stack([u0, w0, v0], axis=1)
                        q_verts[:, 1] = np.stack([u0, w0, v1], axis=1)
                        q_verts[:, 2] = np.stack([u1, w0, v1], axis=1)
                        q_verts[:, 3] = np.stack([u1, w0, v0], axis=1)
                    else:
                        q_verts[:, 0] = np.stack([u0, w0, v0], axis=1)
                        q_verts[:, 1] = np.stack([u1, w0, v0], axis=1)
                        q_verts[:, 2] = np.stack([u1, w0, v1], axis=1)
                        q_verts[:, 3] = np.stack([u0, w0, v1], axis=1)
                else:  # Z face, u=X, v=Y
                    if sign > 0:
                        q_verts[:, 0] = np.stack([u0, v0, w0], axis=1)
                        q_verts[:, 1] = np.stack([u1, v0, w0], axis=1)
                        q_verts[:, 2] = np.stack([u1, v1, w0], axis=1)
                        q_verts[:, 3] = np.stack([u0, v1, w0], axis=1)
                    else:
                        q_verts[:, 0] = np.stack([u0, v0, w0], axis=1)
                        q_verts[:, 1] = np.stack([u0, v1, w0], axis=1)
                        q_verts[:, 2] = np.stack([u1, v1, w0], axis=1)
                        q_verts[:, 3] = np.stack([u1, v0, w0], axis=1)

                # Z-up (x, y, z) -> glTF Y-up (x, z, -y), centered XZ on ground Y=0
                qv_flat = q_verts.reshape(-1, 3)
                qv_gltf = np.stack([qv_flat[:, 0] - scale_m * 0.5, qv_flat[:, 2], -(qv_flat[:, 1] - scale_m * 0.5)], axis=1)

                idx_base = v_offset + np.arange(nq, dtype=np.int32) * 4
                f1 = np.stack([idx_base, idx_base + 1, idx_base + 2], axis=1)
                f2 = np.stack([idx_base, idx_base + 2, idx_base + 3], axis=1)
                f_all = np.concatenate([f1, f2], axis=0)

                c_idx = np.asarray(quads_c, dtype=np.int32)
                q_rgb = pal_arr[c_idx]
                q_rgba = np.concatenate([q_rgb, np.full((nq, 1), 255, dtype=np.uint8)], axis=1)
                v_rgba = np.repeat(q_rgba, 4, axis=0)

                verts_list.append(qv_gltf)
                faces_list.append(f_all)
                colors_list.append(v_rgba)
                v_offset += nq * 4

        V = np.concatenate(verts_list, axis=0)
        F = np.concatenate(faces_list, axis=0)
        C = np.concatenate(colors_list, axis=0)
        mesh = trimesh.Trimesh(vertices=V, faces=F, vertex_colors=C, process=False)
        b = mesh.bounds
        cxz = 0.5 * (b[0] + b[1])
        mesh.apply_translation([-cxz[0], -b[0][1], -cxz[2]])

        stats = {
            "res": R,
            "occupied_voxels": n_voxels,
            "greedy_quads": len(F) // 2,
            "triangles": len(F),
            "vertices": len(V),
            "n_calls": len(self.calls),
            "n_palette_colors": len(self.palette) - 1,
            "mesh_seconds": round(time.monotonic() - t0, 3),
        }
        return mesh, stats


# ------------------------------------------------------------------
# Safe Sandboxed Execution & Live Slider Extraction
# ------------------------------------------------------------------

_SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "range": range,
    "len": len,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "tuple": tuple,
    "list": list,
    "dict": dict,
    "enumerate": enumerate,
    "zip": zip,
    "sum": sum,
    "True": True,
    "False": False,
    "None": None,
}

_FORBIDDEN_AST = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try, ast.While)


def strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    # Handle truncated unclosed code fence gracefully (e.g., ```python\n...)
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.S | re.I)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def extract_params_from_code(code: str) -> dict[str, Any]:
    """Extract top-level `PARAMS = {...}` or simple scalar/hex assignments for Live Studio sliders."""
    code = strip_code_fences(code)
    params: dict[str, Any] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return params
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "PARAMS" and isinstance(node.value, ast.Dict):
                for k_node, v_node in zip(node.value.keys, node.value.values):
                    if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and isinstance(v_node, ast.Constant):
                        if isinstance(v_node.value, (int, float, str)):
                            params[k_node.value] = v_node.value
            elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float, str)):
                if name.isupper() or name.startswith("col_") or name.startswith("c_"):
                    params[name] = node.value.value
    return params


def execute_pocketvoxel_code(
    code: str,
    *,
    res: int = 64,
    track_parts: bool = True,
    param_overrides: dict[str, Any] | None = None,
) -> tuple[VoxelCanvas, float]:
    """Safely compile & execute a PocketVoxel Python script into a VoxelCanvas.

    Supports both:
      1) Function style: `def build(v: VoxelCanvas, P: dict = ...): ...` or `def build(v): ...`
      2) Direct script style using pre-injected variable `v` (`v.box(...)`, `v.superquadric(...)`, etc.)
    """
    src = strip_code_fences(code)
    # Strip harmless `from pocket_voxel import ...` or `import math` lines safely
    clean_lines = []
    for line in src.splitlines():
        st = line.strip()
        if st.startswith("import math") or st.startswith("from math import") or "pocket_voxel" in st or "VoxelCanvas" in st and st.startswith(("import ", "from ")):
            continue
        clean_lines.append(line)
    src = "\n".join(clean_lines)

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST):
            raise ValueError(f"Disallowed syntax in PocketVoxel script: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder identifier: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute: {node.attr}")

    t0 = time.monotonic()
    canvas = VoxelCanvas(res=res, track_parts=track_parts)
    env: dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        "math": math,
        "VoxelCanvas": VoxelCanvas,
        "v": canvas,
    }
    exec(compile(tree, "<pocketvoxel>", "exec"), env, env)

    # Apply parameter overrides if PARAMS dict exists or top-level constants exist
    if param_overrides:
        if isinstance(env.get("PARAMS"), dict):
            env["PARAMS"].update(param_overrides)
        for k, val in param_overrides.items():
            if k in env:
                env[k] = val

    # If user defined `build(v)` (and script didn't already draw into `v`), invoke it!
    if "build" in env and callable(env["build"]) and len(canvas.calls) == 0:
        fn = env["build"]
        try:
            import inspect
            n_args = len(inspect.signature(fn).parameters)
        except Exception:
            n_args = 1
        if n_args >= 2 and isinstance(env.get("PARAMS"), dict):
            fn(canvas, env["PARAMS"])
        else:
            fn(canvas)
    elif isinstance(env.get("v"), VoxelCanvas) and env["v"] is not canvas and len(env["v"].calls) > 0:
        canvas = env["v"]

    return canvas, round(time.monotonic() - t0, 4)
