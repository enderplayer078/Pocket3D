"""Pocket3D High-Craft Multi-Part Geometry & Cycles PBR Toolkit (`p3d_kit`).

Runs natively inside Blender 5.2.5 LTS (`bpy` + `bmesh`) in millimeters, 100% interoperable
with `sand3d` (`s3d.at`, `s3d.assembly`, `s3d.cut`, `s3d.join`, `s3d.export`).
Gives Local LLMs high-level, industrial-design primitives (`dome`, `spherical_patch`, `torus`,
`revolve`, `tube_path`, `bevel_box`, `bevel_cyl`, `rounded_ring`) and Cycles/glTF PBR shaders
(`glossy_plastic`, `satin_plastic`, `matte_rubber`, `anodized_metal`, `chrome`, `brass`, `glass`,
`ceramic`, `leather`, `wood_oak`, `wood_walnut`, `fabric`, `emissive`) so multi-part models look
crisp, realistic, and remain 100% parametric for live sliders.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import bmesh
import bpy
from mathutils import Matrix, Vector
import sand3d as s3d


# ---------------------------------------------------------------------------
# Internal Mesh Helpers
# ---------------------------------------------------------------------------
def _hex_to_rgba(hex_str: str | None, fallback: str = "#cccccc") -> tuple[float, float, float, float]:
    h = (hex_str or fallback).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        h = fallback.lstrip("#")
    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
    except ValueError:
        r, g, b = 0.8, 0.8, 0.8
    # Convert sRGB hex -> linear RGB for Blender Principled BSDF
    def _s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_s2l(r), _s2l(g), _s2l(b), 1.0)


def _finalize_bmesh(name: str, bm: bmesh.types.BMesh, smooth: bool = True, auto_angle_deg: float = 42.0) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
        # Add subtle edge-split / weighted normal feel via smooth by angle modifier if crisp creases needed
        if auto_angle_deg < 89.0:
            mod = obj.modifiers.new("SmoothCrease", type="EDGE_SPLIT")
            mod.split_angle = math.radians(auto_angle_deg)
            mod.use_edge_angle = True
            mod.use_edge_sharp = False
    return obj


# ---------------------------------------------------------------------------
# High-Craft Parametric Primitives (Units: millimeters, matching sand3d!)
# ---------------------------------------------------------------------------
def dome(
    name: str,
    r: float = 45.0,
    half: str = "top",
    start_deg: float = 0.0,
    end_deg: float = 90.0,
    thickness: float = 0.0,
    segs: int = 64,
    rings: int = 24,
    *,
    radius: float | None = None,
) -> bpy.types.Object:
    """Create a crisp smooth spherical dome/hemisphere centered at sphere origin (0, 0, 0).

    - `half="top"` spans latitude `[+start_deg, +end_deg]` (0=equator, 90=north pole).
    - `half="bottom"` spans latitude `[-end_deg, -start_deg]` (-90=south pole, 0=equator).
    - `thickness > 0` creates a thick hollow shell; `thickness == 0` closes the flat cut plane (solid).
    """
    r = max(1.0, float(radius if radius is not None else r))
    s_d = max(0.0, min(88.0, float(start_deg)))
    e_d = max(s_d + 2.0, min(90.0, float(end_deg)))
    segs = max(16, min(128, int(segs)))
    rings = max(8, min(64, int(rings)))

    if str(half).lower().startswith("b"):
        lat0, lat1 = math.radians(-e_d), math.radians(-s_d)
    else:
        lat0, lat1 = math.radians(s_d), math.radians(e_d)

    bm = bmesh.new()
    grid = []
    for i in range(rings + 1):
        lat = lat0 + (lat1 - lat0) * (i / rings)
        cl, sl = math.cos(lat), math.sin(lat)
        if abs(cl) < 1e-5:
            pole = bm.verts.new((0.0, 0.0, r * sl))
            grid.append([pole])
        else:
            row = []
            for j in range(segs):
                lon = 2.0 * math.pi * (j / segs)
                # lon=0 at -Y (front), +90 at +X (right)
                x = r * cl * math.sin(lon)
                y = -r * cl * math.cos(lon)
                z = r * sl
                row.append(bm.verts.new((x, y, z)))
            grid.append(row)

    for i in range(rings):
        r0, r1 = grid[i], grid[i + 1]
        if len(r0) == 1 and len(r1) > 1:
            p = r0[0]
            for j in range(segs):
                bm.faces.new((p, r1[(j + 1) % segs], r1[j]))
        elif len(r1) == 1 and len(r0) > 1:
            p = r1[0]
            for j in range(segs):
                bm.faces.new((r0[j], r0[(j + 1) % segs], p))
        elif len(r0) > 1 and len(r1) > 1:
            for j in range(segs):
                jn = (j + 1) % segs
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    # Close open boundary rings cleanly if solid (thickness == 0)
    if thickness <= 0.0:
        if len(grid[0]) > 1:
            bm.faces.new(list(reversed(grid[0])))
        if len(grid[-1]) > 1:
            bm.faces.new(grid[-1])

    obj = _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=50.0)
    if thickness > 0.0:
        sol = obj.modifiers.new("Shell", type="SOLIDIFY")
        sol.thickness = float(thickness)
        sol.offset = -1.0
    return obj


def spherical_patch(
    name: str,
    r: float = 45.0,
    lat_min: float = 8.0,
    lat_max: float = 82.0,
    lon_min: float = -35.0,
    lon_max: float = 35.0,
    thickness: float = 1.6,
    segs_u: int = 32,
    segs_v: int = 20,
    *,
    radius: float | None = None,
) -> bpy.types.Object:
    """Create a solid conformal curved stripe/panel hugging a sphere of radius `r`.

    Coordinates:
      - `lat_min..lat_max` in degrees (-90=south pole, 0=equator, +90=north pole)
      - `lon_min..lon_max` in degrees (0=front -Y, +90=right +X, -90=left -X, ±180=back +Y)
      - Extruded cleanly from `r - 0.35` to `r + thickness` so there is zero gap or z-fighting!
    """
    rad_val = float(radius if radius is not None else r)
    r_in = max(0.5, rad_val - 0.35)
    r_out = max(r_in + 0.4, rad_val + max(0.4, float(thickness)))
    lat0_d = max(-89.2, min(89.2, float(lat_min)))
    lat1_d = max(-89.2, min(89.2, float(lat_max)))
    if lat1_d < lat0_d:
        lat0_d, lat1_d = lat1_d, lat0_d
    if lat1_d - lat0_d < 1.5:
        mid = 0.5 * (lat0_d + lat1_d)
        lat0_d, lat1_d = max(-89.2, mid - 1.5), min(89.2, mid + 1.5)
    lon0_d, lon1_d = float(lon_min), float(lon_max)
    if lon1_d < lon0_d:
        lon0_d, lon1_d = lon1_d, lon0_d
    if lon1_d - lon0_d < 2.0:
        lon1_d = lon0_d + 4.0
    lat0, lat1 = math.radians(lat0_d), math.radians(lat1_d)
    lon0, lon1 = math.radians(lon0_d), math.radians(lon1_d)
    nu = max(4, min(96, int(segs_u)))
    nv = max(4, min(64, int(segs_v)))

    bm = bmesh.new()
    full_wrap = abs((lon1 - lon0) - 2.0 * math.pi) < 1e-3
    u_count = nu if full_wrap else nu + 1

    def _pt(rad: float, lat: float, lon: float) -> tuple[float, float, float]:
        cl, sl = math.cos(lat), math.sin(lat)
        return (rad * cl * math.sin(lon), -rad * cl * math.cos(lon), rad * sl)

    outer = []
    inner = []
    for iv in range(nv + 1):
        lat = lat0 + (lat1 - lat0) * (iv / nv)
        ro, ri = [], []
        for iu in range(u_count):
            lon = lon0 + (lon1 - lon0) * (iu / nu)
            ro.append(bm.verts.new(_pt(r_out, lat, lon)))
            ri.append(bm.verts.new(_pt(r_in, lat, lon)))
        outer.append(ro)
        inner.append(ri)

    for iv in range(nv):
        for iu in range(nu):
            iun = (iu + 1) % u_count
            bm.faces.new((outer[iv][iu], outer[iv][iun], outer[iv + 1][iun], outer[iv + 1][iu]))
            bm.faces.new((inner[iv][iun], inner[iv][iu], inner[iv + 1][iu], inner[iv + 1][iun]))

    # Side walls (bottom lat, top lat, left lon, right lon)
    for iu in range(nu):
        iun = (iu + 1) % u_count
        bm.faces.new((inner[0][iu], inner[0][iun], outer[0][iun], outer[0][iu]))
        bm.faces.new((outer[nv][iu], outer[nv][iun], inner[nv][iun], inner[nv][iu]))
    if not full_wrap:
        for iv in range(nv):
            bm.faces.new((outer[iv][0], outer[iv + 1][0], inner[iv + 1][0], inner[iv][0]))
            bm.faces.new((inner[iv][nu], inner[iv + 1][nu], outer[iv + 1][nu], outer[iv][nu]))

    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=42.0)


def torus(
    name: str,
    major_r: float = 40.0,
    minor_r: float = 5.0,
    segs: int = 64,
    tube_segs: int = 24,
    axis: str = "z",
    *,
    radius: float | None = None,
    tube: float | None = None,
    r: float | None = None,
) -> bpy.types.Object:
    """Create a smooth torus ring centered at (0, 0, 0) aligned to axis 'x', 'y', or 'z'."""
    R = max(0.5, float(radius if radius is not None else major_r))
    mr = tube if tube is not None else (r if r is not None else minor_r)
    r = max(0.2, float(mr))
    segs = max(16, min(128, int(segs)))
    tube_segs = max(8, min(64, int(tube_segs)))

    bm = bmesh.new()
    rings = []
    for i in range(segs):
        theta = 2.0 * math.pi * (i / segs)
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for j in range(tube_segs):
            phi = 2.0 * math.pi * (j / tube_segs)
            cp, sp = math.cos(phi), math.sin(phi)
            rr = R + r * cp
            x, y, z = rr * ct, rr * st, r * sp
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(segs):
        in_ = (i + 1) % segs
        for j in range(tube_segs):
            jn = (j + 1) % tube_segs
            bm.faces.new((rings[i][j], rings[in_][j], rings[in_][jn], rings[i][jn]))

    ax = str(axis).lower()
    if ax == "x":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2.0, 3, "Y"))
    elif ax == "y":
        bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2.0, 3, "X"))

    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=65.0)


def revolve(
    name: str,
    profile_rz: Sequence[Sequence[float]],
    segs: int = 64,
    cap_ends: bool = True,
) -> bpy.types.Object:
    """Revolve a 2D list of `(radius_mm, z_mm)` points around the Z axis (also accepts 3D `(x, y, z)` gracefully)."""
    pts: list[tuple[float, float]] = []
    for p in profile_rz:
        if len(p) >= 3:
            rr, zz = math.hypot(float(p[0]), float(p[1])), float(p[2])
        else:
            rr, zz = max(0.0, float(p[0])), float(p[1])
        if not pts or abs(rr - pts[-1][0]) > 1e-4 or abs(zz - pts[-1][1]) > 1e-4:
            pts.append((max(0.0, rr), zz))
    if len(pts) < 2:
        raise ValueError("revolve() requires at least 2 distinct (r, z) points")
    segs = max(16, min(128, int(segs)))

    bm = bmesh.new()
    rows = []
    for r, z in pts:
        if r <= 1e-4:
            rows.append([bm.verts.new((0.0, 0.0, z))])
        else:
            row = []
            for j in range(segs):
                a = 2.0 * math.pi * (j / segs)
                row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
            rows.append(row)

    for i in range(len(rows) - 1):
        r0, r1 = rows[i], rows[i + 1]
        if len(r0) == 1 and len(r1) > 1:
            p = r0[0]
            for j in range(segs):
                bm.faces.new((p, r1[j], r1[(j + 1) % segs]))
        elif len(r1) == 1 and len(r0) > 1:
            p = r1[0]
            for j in range(segs):
                bm.faces.new((r0[j], p, r0[(j + 1) % segs]))
        elif len(r0) > 1 and len(r1) > 1:
            for j in range(segs):
                jn = (j + 1) % segs
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    if cap_ends:
        if len(rows[0]) > 1:
            bm.faces.new(list(reversed(rows[0])))
        if len(rows[-1]) > 1:
            bm.faces.new(rows[-1])

    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=42.0)


def tube_path(
    name: str,
    points_xyz: Sequence[Sequence[float]],
    radius: float = 6.0,
    segs: int = 20,
    subdiv: int = 6,
    closed: bool = False,
    *,
    r: float | None = None,
) -> bpy.types.Object:
    """Sweep a smooth circular tube along a 3D `(x, y, z)` polyline (also accepts 2D `(x, y)` gracefully)."""
    raw: list[Vector] = []
    for p in points_xyz:
        v = Vector((float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0))
        if not raw or (v - raw[-1]).length > 1e-4:
            raw.append(v)
    if len(raw) < 2:
        raise ValueError("tube_path() requires at least 2 distinct (x, y, z) points")
    rad = max(0.3, float(r if r is not None else radius))
    segs = max(8, min(48, int(segs)))

    # Catmull-Rom smooth subdivision
    pts: list[Vector] = []
    if len(raw) == 2 or subdiv <= 1:
        pts = raw
    else:
        n = len(raw)
        n_seg = n if closed else n - 1
        for i in range(n_seg):
            p0 = raw[(i - 1) % n] if closed else raw[max(0, i - 1)]
            p1 = raw[i % n]
            p2 = raw[(i + 1) % n]
            p3 = raw[(i + 2) % n] if closed else raw[min(n - 1, i + 2)]
            steps = subdiv
            for s in range(steps):
                t = s / steps
                t2, t3 = t * t, t * t * t
                v = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                pts.append(v)
        if not closed:
            pts.append(raw[-1])

    bm = bmesh.new()
    rings = []
    prev_n: Vector | None = None
    m = len(pts)
    for i, p in enumerate(pts):
        if closed:
            tang = (pts[(i + 1) % m] - pts[(i - 1) % m]).normalized()
        elif i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == m - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        if tang.length < 1e-6:
            tang = Vector((0, 0, 1))
        if prev_n is None:
            ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
            n_vec = tang.cross(ref).normalized()
        else:
            n_vec = (prev_n - tang * prev_n.dot(tang))
            if n_vec.length < 1e-6:
                ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
                n_vec = tang.cross(ref).normalized()
            else:
                n_vec.normalize()
        prev_n = n_vec
        b_vec = tang.cross(n_vec).normalized()
        ring = []
        for j in range(segs):
            a = 2.0 * math.pi * (j / segs)
            v = p + (n_vec * math.cos(a) + b_vec * math.sin(a)) * rad
            ring.append(bm.verts.new(v))
        rings.append(ring)

    n_links = m if closed else m - 1
    for i in range(n_links):
        in_ = (i + 1) % m
        for j in range(segs):
            jn = (j + 1) % segs
            bm.faces.new((rings[i][j], rings[i][jn], rings[in_][jn], rings[in_][j]))
    if not closed:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=55.0)


def bevel_box(
    name: str,
    w: float = 100.0,
    d: float = 60.0,
    h: float = 50.0,
    bevel: float = 4.0,
    segments: int = 4,
    center_z: bool = False,
    *,
    width: float | None = None,
    depth: float | None = None,
    height: float | None = None,
    size: Sequence[float] | None = None,
) -> bpy.types.Object:
    """Create an industrial-design box with smooth beveled edges (bottom at Z=0 unless center_z=True)."""
    if size is not None and len(size) >= 3:
        w, d, h = float(size[0]), float(size[1]), float(size[2])
    w = max(0.5, float(width if width is not None else w))
    d = max(0.5, float(depth if depth is not None else d))
    h = max(0.5, float(height if height is not None else h))
    bev = max(0.0, min(float(bevel), min(w, d, h) * 0.42))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, verts=bm.verts, vec=(w, d, h))
    if not center_z:
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, h * 0.5))
    if bev > 0.05:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bev,
            offset_type="OFFSET",
            segments=max(1, min(8, int(segments))),
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=35.0)


def bevel_cyl(
    name: str,
    r: float = 25.0,
    h: float = 40.0,
    bevel: float = 2.0,
    segments: int = 3,
    segs: int = 64,
    center_z: bool = False,
    *,
    radius: float | None = None,
    height: float | None = None,
) -> bpy.types.Object:
    """Create a smooth cylinder with chamfered/beveled top & bottom rims (bottom at Z=0 unless center_z=True)."""
    r = max(0.3, float(radius if radius is not None else r))
    h = max(0.3, float(height if height is not None else h))
    bev = max(0.0, min(float(bevel), min(r * 0.45, h * 0.45)))
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=max(16, min(128, int(segs))),
        radius1=r,
        radius2=r,
        depth=h,
    )
    if not center_z:
        bmesh.ops.translate(bm, verts=bm.verts, vec=(0.0, 0.0, h * 0.5))
    if bev > 0.05:
        cap_edges = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-3]
        if cap_edges:
            bmesh.ops.bevel(
                bm,
                geom=cap_edges,
                offset=bev,
                offset_type="OFFSET",
                segments=max(1, min(6, int(segments))),
                profile=0.5,
                affect="EDGES",
                clamp_overlap=True,
            )
    return _finalize_bmesh(name, bm, smooth=True, auto_angle_deg=38.0)


def rounded_ring(
    name: str,
    outer_r: float = 20.0,
    inner_r: float = 12.0,
    h: float = 8.0,
    bevel: float = 0.8,
    segs: int = 64,
    center_z: bool = False,
    *,
    height: float | None = None,
) -> bpy.types.Object:
    """Create a hollow beveled cylindrical bezel/ring (e.g. button housing, lens barrel, rim)."""
    ro = max(1.0, float(outer_r))
    ri = max(0.3, min(ro - 0.3, float(inner_r)))
    h = max(0.4, float(height if height is not None else h))
    bev = max(0.0, min(float(bevel), (ro - ri) * 0.35, h * 0.35))
    z0 = -h * 0.5 if center_z else 0.0
    z1 = z0 + h
    if bev > 0.05:
        prof = [
            (ri + bev, z0),
            (ro - bev, z0),
            (ro, z0 + bev),
            (ro, z1 - bev),
            (ro - bev, z1),
            (ri + bev, z1),
            (ri, z1 - bev),
            (ri, z0 + bev),
            (ri + bev, z0),
        ]
    else:
        prof = [(ri, z0), (ro, z0), (ro, z1), (ri, z1), (ri, z0)]
    return revolve(name, prof, segs=segs, cap_ends=False)


# ---------------------------------------------------------------------------
# Cycles / glTF 2.0 Studio PBR Materials
# ---------------------------------------------------------------------------
# Map high-craft PBR presets directly onto sand3d native material kinds + Cycles PBR overrides
PBR_PRESETS: dict[str, dict[str, float | str]] = {
    "glossy_plastic": {"s3d_kind": "glossy_plastic", "color": "#e52521", "metallic": 0.0, "roughness": 0.12, "clearcoat": 0.90, "ior": 1.49},
    "satin_plastic": {"s3d_kind": "plastic", "color": "#f4f4f6", "metallic": 0.0, "roughness": 0.26, "clearcoat": 0.35, "ior": 1.46},
    "matte_plastic": {"s3d_kind": "plastic", "color": "#23262d", "metallic": 0.0, "roughness": 0.58, "clearcoat": 0.05, "ior": 1.45},
    "matte_rubber": {"s3d_kind": "rubber", "color": "#1a1c20", "metallic": 0.0, "roughness": 0.78, "clearcoat": 0.0, "ior": 1.42},
    "anodized_metal": {"s3d_kind": "aluminium", "color": "#383e47", "metallic": 0.92, "roughness": 0.28, "clearcoat": 0.15, "ior": 1.50},
    "brushed_steel": {"s3d_kind": "brushed_steel", "color": "#c8ced6", "metallic": 0.96, "roughness": 0.24, "clearcoat": 0.05, "ior": 1.50},
    "chrome": {"s3d_kind": "chrome", "color": "#e8ecf0", "metallic": 1.0, "roughness": 0.06, "clearcoat": 0.20, "ior": 1.50},
    "brass": {"s3d_kind": "brass", "color": "#d4a84f", "metallic": 0.96, "roughness": 0.20, "clearcoat": 0.10, "ior": 1.50},
    "copper": {"s3d_kind": "copper", "color": "#c8754d", "metallic": 0.96, "roughness": 0.22, "clearcoat": 0.10, "ior": 1.50},
    "glass": {"s3d_kind": "glass", "color": "#eef6ff", "metallic": 0.0, "roughness": 0.04, "clearcoat": 0.50, "transmission": 0.92, "ior": 1.52},
    "tinted_glass": {"s3d_kind": "glass", "color": "#243b55", "metallic": 0.0, "roughness": 0.06, "clearcoat": 0.60, "transmission": 0.72, "ior": 1.52},
    "ceramic": {"s3d_kind": "ceramic", "color": "#f5f1e8", "metallic": 0.0, "roughness": 0.16, "clearcoat": 0.75, "ior": 1.52},
    "wood_oak": {"s3d_kind": "oak", "color": "#b88754", "metallic": 0.0, "roughness": 0.46, "clearcoat": 0.12, "ior": 1.45},
    "wood_walnut": {"s3d_kind": "walnut", "color": "#5e3e26", "metallic": 0.0, "roughness": 0.42, "clearcoat": 0.18, "ior": 1.45},
    "leather": {"s3d_kind": "leather", "color": "#2f241f", "metallic": 0.0, "roughness": 0.52, "clearcoat": 0.15, "ior": 1.45},
    "fabric": {"s3d_kind": "fabric", "color": "#5b6470", "metallic": 0.0, "roughness": 0.88, "clearcoat": 0.0, "ior": 1.40},
    "emissive": {"s3d_kind": "light", "color": "#fff2cc", "metallic": 0.0, "roughness": 0.20, "clearcoat": 0.0, "emission": 4.0, "ior": 1.45},
}


PBR_ALIASES: dict[str, str] = {
    "matte_leather": "leather",
    "black_leather": "leather",
    "glossy_metal": "chrome",
    "polished_metal": "chrome",
    "silver": "chrome",
    "metal": "anodized_metal",
    "aluminum": "anodized_metal",
    "aluminium": "anodized_metal",
    "matte_metal": "anodized_metal",
    "steel": "brushed_steel",
    "gold": "brass",
    "wood": "wood_oak",
    "plastic": "satin_plastic",
    "rubber": "matte_rubber",
    "matte_black": "matte_plastic",
    "glow": "emissive",
    "led": "emissive",
    "light": "emissive",
}


def pbr(
    obj: bpy.types.Object | Iterable[bpy.types.Object],
    preset: str = "satin_plastic",
    *,
    color: str | None = None,
    roughness: float | None = None,
    metallic: float | None = None,
    clearcoat: float | None = None,
    emission: float | None = None,
) -> bpy.types.Object | Iterable[bpy.types.Object]:
    """Apply rich Cycles + glTF 2.0 Principled BSDF materials via sand3d's native material registry."""
    key = str(preset).lower().strip()
    key = PBR_ALIASES.get(key, key)
    spec = PBR_PRESETS.get(key, PBR_PRESETS["satin_plastic"])
    s3d_kind = str(spec["s3d_kind"])
    col_hex = color or str(spec["color"])
    met = float(spec["metallic"] if metallic is None else metallic)
    rgh = float(spec["roughness"] if roughness is None else roughness)
    coat = float(spec.get("clearcoat", 0.0) if clearcoat is None else clearcoat)
    trans = float(spec.get("transmission", 0.0))
    em = float(spec.get("emission", 0.0) if emission is None else emission)
    ior = float(spec.get("ior", 1.48))

    kwargs: dict[str, float | str] = {
        "color": col_hex,
        "roughness": rgh,
        "metallic": met,
        "ior": ior,
    }
    if trans > 0.0:
        kwargs["transmission"] = trans
    if em > 0.0:
        kwargs["emission"] = em

    targets = [obj] if isinstance(obj, bpy.types.Object) else list(obj)
    for t in targets:
        if t is None or t.type != "MESH" or t.data is None:
            continue
        s3d.material(t, s3d_kind, **kwargs)
        # Enhance clearcoat directly on the registered Principled BSDF for mirror-like glossy shells!
        if coat > 0.0 and t.data.materials:
            mat = t.data.materials[0]
            if mat and mat.use_nodes and mat.node_tree:
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf is not None and "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = coat
                    if "Coat Roughness" in bsdf.inputs:
                        bsdf.inputs["Coat Roughness"].default_value = 0.06
    return obj


# Thin placement/grouping aliases matching sand3d conventions cleanly
def place(
    obj: bpy.types.Object,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
    *,
    pos: Sequence[float] | None = None,
    rot: Sequence[float] | None = None,
) -> bpy.types.Object:
    if pos is not None and len(pos) >= 3:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    if rot is not None and len(rot) >= 3:
        rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2])
    return s3d.at(obj, x=float(x), y=float(y), z=float(z), rx=float(rx), ry=float(ry), rz=float(rz))


def group(name: str, *parts: bpy.types.Object) -> bpy.types.Object:
    valid = [p for p in parts if p is not None]
    return s3d.assembly(name, *valid)
