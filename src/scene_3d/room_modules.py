"""Modular High-Craft Parametric Isometric 3D Room & Furniture Primitives (`sand3d 1.7.0`).

Coordinate Convention (strictly standardized for zero-bug AI Scene Composition):
  - Units: millimeters (1 m = 1000 mm).
  - Room floor spans X in [-room_w/2, +room_w/2], Y in [-room_d/2, +room_d/2], floor top at Z = 0.
  - Cutaway Isometric Diorama Walls:
      * Back Wall along Y = +room_d/2 (inner face at Y = +room_d/2, extends outward to +room_d/2 + wall_t)
      * Left Wall along X = -room_w/2 (inner face at X = -room_w/2, extends outward to -room_w/2 - wall_t)
      * Front (-Y) and Right (+X) are open cutaway sides for unobstructed Isometric camera view!
  - Every furniture module is built centered at (0, 0) in X/Y with bottom at Z = 0,
    and its FRONT faces -Y (so `yaw=0` backs onto Back Wall +Y; `yaw=270` backs onto Left Wall -X).
"""
from __future__ import annotations

import math
from typing import Any

try:
    import sand3d as s3d
except ImportError:
    s3d = None  # Allows importing ASSET_CATALOG inside wepm-mlx venv without bpy/sand3d

VALID_MATERIALS = {
    "oak", "walnut", "pine", "birch", "steel", "brushed_steel", "chrome", "aluminium",
    "brass", "copper", "painted_metal", "plastic", "glossy_plastic", "rubber",
    "glass", "ceramic", "fabric", "velvet", "leather", "marble", "concrete", "light",
}

# Default bounding sizes (w, d, h in mm) and placement metadata for Spatial Verifier + LLM Prompt
ASSET_CATALOG: dict[str, dict[str, Any]] = {
    "bed": {"w": 1500, "d": 1950, "h": 920, "walkable": False, "wall_prefer": True, "desc": "Platform bed with headboard, mattress, duvet & 2 pillows"},
    "desk": {"w": 1350, "d": 680, "h": 1150, "walkable": False, "wall_prefer": True, "desc": "Modern desk with drawers, computer monitor & keyboard"},
    "chair": {"w": 480, "d": 480, "h": 860, "walkable": False, "wall_prefer": False, "desc": "Wooden/fabric chair with cushion & slatted backrest"},
    "sofa": {"w": 1750, "d": 820, "h": 800, "walkable": False, "wall_prefer": True, "desc": "3-seater cozy sofa with armrests, cushions & back pillows"},
    "coffee_table": {"w": 780, "d": 780, "h": 420, "walkable": False, "wall_prefer": False, "desc": "Round coffee table with lower shelf & 4 tapered legs"},
    "dining_table": {"w": 1200, "d": 740, "h": 750, "walkable": False, "wall_prefer": False, "desc": "Rectangular dining table with apron & 4 legs"},
    "bookshelf": {"w": 840, "d": 320, "h": 1560, "walkable": False, "wall_prefer": True, "desc": "4-tier wooden bookcase filled with colorful books"},
    "nightstand": {"w": 460, "d": 420, "h": 740, "walkable": False, "wall_prefer": True, "desc": "Bedside nightstand with 2 drawers & glowing table lamp"},
    "wardrobe": {"w": 960, "d": 540, "h": 1820, "walkable": False, "wall_prefer": True, "desc": "Tall 2-door wooden wardrobe with brass handles"},
    "tv_stand": {"w": 1400, "d": 420, "h": 1080, "walkable": False, "wall_prefer": True, "desc": "Low media console with drawers & widescreen TV"},
    "floor_lamp": {"w": 360, "d": 360, "h": 1580, "walkable": False, "wall_prefer": False, "desc": "Tall studio standing floor lamp with warm glowing shade"},
    "potted_plant": {"w": 360, "d": 360, "h": 820, "walkable": False, "wall_prefer": False, "desc": "Ceramic planter pot with layered lush indoor foliage"},
    "rug": {"w": 1600, "d": 1200, "h": 16, "walkable": True, "wall_prefer": False, "desc": "Soft woven floor rug (walkable; furniture may sit on top)"},
    "round_rug": {"w": 1350, "d": 1350, "h": 16, "walkable": True, "wall_prefer": False, "desc": "Soft circular floor rug (walkable; furniture may sit on top)"},
}


def _mat(kind: str | None, fallback: str) -> str:
    k = (kind or "").strip().lower()
    return k if k in VALID_MATERIALS else fallback


def _hex(color: str | None, fallback: str) -> str:
    c = (color or "").strip()
    if len(c) == 7 and c.startswith("#"):
        return c.lower()
    return fallback


def build_room_shell(
    *,
    room_w: float = 3600.0,
    room_d: float = 3600.0,
    wall_h: float = 2350.0,
    wall_t: float = 160.0,
    floor_t: float = 140.0,
    wall_color: str = "#f3ead8",
    floor_color: str = "#c59868",
    floor_material: str = "oak",
    trim_color: str = "#e8dcc6",
    accent_light_color: str = "#ffe4b5",
    window_wall: str = "back",  # "back" | "left" | "both" | "none"
    neon_strip: bool = False,
    neon_color: str = "#7c3aed",
) -> Any:
    """Build cutaway Isometric Diorama Room shell (floor slab, plinth, 2 walls, trim, window, decor)."""
    parts = []
    f_mat = _mat(floor_material, "oak")
    f_col = _hex(floor_color, "#c59868")
    w_col = _hex(wall_color, "#f3ead8")
    t_col = _hex(trim_color, "#e8dcc6")

    # 1. Diorama base plinth + wooden/tile floor slab (top surface strictly at Z = 0.0!)
    total_w = room_w + wall_t
    total_d = room_d + wall_t
    # Shift floor slightly so inner room spans [-room_w/2, +room_w/2] x [-room_d/2, +room_d/2]
    cx = -wall_t / 2.0
    cy = wall_t / 2.0

    plinth = s3d.at(s3d.box("diorama_plinth", total_w + 80.0, total_d + 80.0, floor_t * 0.55), x=cx, y=cy, z=-floor_t * 1.55)
    s3d.material(plinth, "walnut", color="#5a3f2b", roughness=0.65)
    parts.append(plinth)

    floor_slab = s3d.at(s3d.box("room_floor", total_w, total_d, floor_t), x=cx, y=cy, z=-floor_t)
    s3d.material(floor_slab, f_mat, color=f_col, roughness=0.48)
    parts.append(floor_slab)

    # Subtle plank grooves across the floor for realistic isometric depth
    n_planks = max(6, int(room_d // 380))
    step_y = room_d / n_planks
    for i in range(1, n_planks):
        py = -room_d / 2.0 + i * step_y
        seam = s3d.at(s3d.box(f"floor_seam_{i}", room_w - 20.0, 5.0, 2.5), x=0.0, y=py, z=0.0)
        s3d.material(seam, "walnut", color="#8a623c", roughness=0.7)
        parts.append(seam)

    # 2. Back wall (Y = +room_d/2 .. +room_d/2 + wall_t) & Left wall (X = -room_w/2 - wall_t .. -room_w/2)
    back_wall = s3d.at(
        s3d.box("back_wall", total_w, wall_t, wall_h),
        x=cx,
        y=room_d / 2.0 + wall_t / 2.0,
        z=0.0,
    )
    left_wall = s3d.at(
        s3d.box("left_wall", wall_t, room_d, wall_h),
        x=-room_w / 2.0 - wall_t / 2.0,
        y=0.0,
        z=0.0,
    )

    # Optional architectural window cutout on back or left wall
    win_w, win_h, win_z = min(1150.0, room_w * 0.34), 1050.0, 820.0
    if window_wall in ("back", "both"):
        wx = room_w * 0.16
        cut_b = s3d.at(s3d.box("win_cut_back", win_w, wall_t * 2.2, win_h), x=wx, y=room_d / 2.0 + wall_t / 2.0, z=win_z)
        back_wall = s3d.cut(back_wall, cut_b)
        # Window frame + mullions + warm glowing glass + sill
        sill = s3d.at(s3d.box("win_sill_b", win_w + 120.0, wall_t + 65.0, 42.0), x=wx, y=room_d / 2.0 + wall_t / 2.0 - 15.0, z=win_z - 35.0)
        hdr = s3d.at(s3d.box("win_hdr_b", win_w + 100.0, wall_t + 40.0, 40.0), x=wx, y=room_d / 2.0 + wall_t / 2.0, z=win_z + win_h)
        mull_v = s3d.at(s3d.box("win_mv_b", 36.0, 50.0, win_h), x=wx, y=room_d / 2.0 + wall_t * 0.45, z=win_z)
        mull_h = s3d.at(s3d.box("win_mh_b", win_w, 50.0, 36.0), x=wx, y=room_d / 2.0 + wall_t * 0.45, z=win_z + win_h * 0.52)
        pane = s3d.at(s3d.box("win_glass_b", win_w - 20.0, 14.0, win_h - 20.0), x=wx, y=room_d / 2.0 + wall_t * 0.6, z=win_z + 10.0)
        for p in (sill, hdr, mull_v, mull_h):
            s3d.material(p, "oak", color=t_col, roughness=0.45)
        s3d.material(pane, "light", color=_hex(accent_light_color, "#ffe9c4"), emission=2.6)
        parts.extend([sill, hdr, mull_v, mull_h, pane])

    if window_wall in ("left", "both"):
        wy = -room_d * 0.08
        cut_l = s3d.at(s3d.box("win_cut_left", wall_t * 2.2, win_w, win_h), x=-room_w / 2.0 - wall_t / 2.0, y=wy, z=win_z)
        left_wall = s3d.cut(left_wall, cut_l)
        sill_l = s3d.at(s3d.box("win_sill_l", wall_t + 65.0, win_w + 120.0, 42.0), x=-room_w / 2.0 - wall_t / 2.0 + 15.0, y=wy, z=win_z - 35.0)
        mull_vl = s3d.at(s3d.box("win_mv_l", 50.0, 36.0, win_h), x=-room_w / 2.0 - wall_t * 0.45, y=wy, z=win_z)
        mull_hl = s3d.at(s3d.box("win_mh_l", 50.0, win_w, 36.0), x=-room_w / 2.0 - wall_t * 0.45, y=wy, z=win_z + win_h * 0.52)
        pane_l = s3d.at(s3d.box("win_glass_l", 14.0, win_w - 20.0, win_h - 20.0), x=-room_w / 2.0 - wall_t * 0.6, y=wy, z=win_z + 10.0)
        for p in (sill_l, mull_vl, mull_hl):
            s3d.material(p, "oak", color=t_col, roughness=0.45)
        s3d.material(pane_l, "light", color=_hex(accent_light_color, "#ffe9c4"), emission=2.6)
        parts.extend([sill_l, mull_vl, mull_hl, pane_l])

    s3d.material(back_wall, "concrete", color=w_col, roughness=0.82)
    s3d.material(left_wall, "concrete", color=w_col, roughness=0.82)
    parts.extend([back_wall, left_wall])

    # 3. Baseboard trim & top wall cap
    bb_back = s3d.at(s3d.box("baseboard_back", room_w, 22.0, 95.0), x=0.0, y=room_d / 2.0 - 11.0, z=0.0)
    bb_left = s3d.at(s3d.box("baseboard_left", 22.0, room_d, 95.0), x=-room_w / 2.0 + 11.0, y=0.0, z=0.0)
    cap_back = s3d.at(s3d.box("cap_back", total_w + 16.0, wall_t + 16.0, 28.0), x=cx, y=room_d / 2.0 + wall_t / 2.0, z=wall_h)
    cap_left = s3d.at(s3d.box("cap_left", wall_t + 16.0, room_d + 16.0, 28.0), x=-room_w / 2.0 - wall_t / 2.0, y=0.0, z=wall_h)
    for p in (bb_back, bb_left, cap_back, cap_left):
        s3d.material(p, "oak", color=t_col, roughness=0.55)
    parts.extend([bb_back, bb_left, cap_back, cap_left])

    # 4. Optional Wall Art Frames (cozy touch) & Optional Neon LED Strip (gamer mood)
    art1 = s3d.at(s3d.box("wall_art_frame_1", 460.0, 28.0, 560.0), x=-room_w * 0.24, y=room_d / 2.0 - 14.0, z=1280.0)
    art1_in = s3d.at(s3d.box("wall_art_canvas_1", 390.0, 32.0, 490.0), x=-room_w * 0.24, y=room_d / 2.0 - 18.0, z=1315.0)
    s3d.material(art1, "walnut", color="#5a3c24", roughness=0.5)
    s3d.material(art1_in, "fabric", color="#e6b88a" if not neon_strip else _hex(neon_color, "#7c3aed"), roughness=0.7)
    parts.extend([art1, art1_in])

    if neon_strip:
        nc = _hex(neon_color, "#8b5cf6")
        strip_b = s3d.at(s3d.box("neon_back", room_w - 260.0, 22.0, 26.0), x=0.0, y=room_d / 2.0 - 14.0, z=wall_h - 140.0)
        strip_l = s3d.at(s3d.box("neon_left", 22.0, room_d - 260.0, 26.0), x=-room_w / 2.0 + 14.0, y=0.0, z=wall_h - 140.0)
        s3d.material(strip_b, "light", color=nc, emission=6.5)
        s3d.material(strip_l, "light", color="#38bdf8", emission=6.5)
        parts.extend([strip_b, strip_l])

    return s3d.assembly("room_shell", *parts)


# ---------------------------------------------------------------------------
# 14 High-Craft Parametric Furniture & Decor Modules (Front = -Y, Bottom Z=0)
# ---------------------------------------------------------------------------
def build_asset(
    kind: str,
    name: str,
    *,
    w: float | None = None,
    d: float | None = None,
    h: float | None = None,
    color: str | None = None,
    accent_color: str | None = None,
    material: str | None = None,
) -> Any:
    spec = ASSET_CATALOG.get(kind, ASSET_CATALOG["coffee_table"])
    W = float(w or spec["w"])
    D = float(d or spec["d"])
    H = float(h or spec["h"])

    if kind == "bed":
        wood_c = _hex(accent_color, "#9f7247")
        bedding_c = _hex(color, "#d9cbb8")
        leg_h = 130.0
        frame_h = 200.0
        matt_h = 220.0
        frame = s3d.at(s3d.box(f"{name}_frame", W, D, frame_h), z=leg_h)
        s3d.material(frame, _mat(material, "oak"), color=wood_c, roughness=0.5)
        hb = s3d.at(s3d.box(f"{name}_headboard", W, 68.0, H - leg_h), y=D / 2.0 - 34.0, z=leg_h)
        hb = s3d.fillet(hb, r=8.0)
        s3d.material(hb, _mat(material, "oak"), color=wood_c, roughness=0.48)
        matt = s3d.at(s3d.box(f"{name}_mattress", W - 70.0, D - 110.0, matt_h), y=-25.0, z=leg_h + frame_h - 35.0)
        matt = s3d.fillet(matt, r=18.0)
        s3d.material(matt, "fabric", color="#f5f2ec", roughness=0.88)
        duvet = s3d.at(s3d.box(f"{name}_duvet", W - 45.0, D * 0.62, matt_h + 26.0), y=-D * 0.16, z=leg_h + frame_h - 40.0)
        duvet = s3d.fillet(duvet, r=24.0)
        s3d.material(duvet, "fabric", color=bedding_c, roughness=0.88)
        pz = leg_h + frame_h - 35.0 + matt_h
        py = D / 2.0 - 280.0
        p1 = s3d.at(s3d.fillet(s3d.box(f"{name}_p1", W * 0.38, 330.0, 120.0), r=24.0), x=-W * 0.22, y=py, z=pz)
        p2 = s3d.at(s3d.fillet(s3d.box(f"{name}_p2", W * 0.38, 330.0, 120.0), r=24.0), x=W * 0.22, y=py, z=pz)
        for p in (p1, p2):
            s3d.material(p, "fabric", color="#ebe4d8", roughness=0.85)
        legs = []
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            lg = s3d.at(s3d.box(f"{name}_leg{i}", 60.0, 60.0, leg_h), x=sx * (W / 2.0 - 80.0), y=sy * (D / 2.0 - 95.0), z=0.0)
            s3d.material(lg, "walnut", color="#5a3b22", roughness=0.55)
            legs.append(lg)
        return s3d.assembly(name, frame, hb, matt, duvet, p1, p2, *legs)

    if kind == "desk":
        top_c = _hex(color, "#b58555")
        frame_c = _hex(accent_color, "#262a32")
        desk_h = min(750.0, H)
        top_t = 32.0
        leg_h = desk_h - top_t
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, top_t), r=3.0), z=leg_h)
        s3d.material(top, _mat(material, "oak"), color=top_c, roughness=0.42)
        lx = -W / 2.0 + 65.0
        ly = D / 2.0 - 50.0
        lf = s3d.at(s3d.box(f"{name}_lf", 38.0, 38.0, leg_h), x=lx, y=-ly, z=0.0)
        lb = s3d.at(s3d.box(f"{name}_lb", 38.0, 38.0, leg_h), x=lx, y=ly, z=0.0)
        lbot = s3d.at(s3d.box(f"{name}_lbot", 38.0, D - 64.0, 28.0), x=lx, z=0.0)
        beam = s3d.at(s3d.box(f"{name}_beam", W - 180.0, 28.0, 50.0), y=ly - 12.0, z=leg_h - 60.0)
        steel = s3d.join(lf, lb, lbot, beam)
        s3d.material(steel, "painted_metal", color=frame_c, roughness=0.38)
        cab_w = min(380.0, W * 0.28)
        cab_x = W / 2.0 - cab_w / 2.0 - 30.0
        cab = s3d.at(s3d.box(f"{name}_cab", cab_w, D - 50.0, leg_h - 15.0), x=cab_x, z=15.0)
        s3d.material(cab, "painted_metal", color=frame_c, roughness=0.45)
        # Computer monitor + glowing screen + keyboard on desktop!
        mon_stand = s3d.at(s3d.box(f"{name}_mstand", 160.0, 120.0, 16.0), x=-W * 0.08, y=D * 0.20, z=desk_h)
        mon_neck = s3d.at(s3d.box(f"{name}_mneck", 40.0, 30.0, 140.0), x=-W * 0.08, y=D * 0.23, z=desk_h + 16.0)
        mon_body = s3d.at(s3d.box(f"{name}_mbody", 540.0, 28.0, 320.0), x=-W * 0.08, y=D * 0.22, z=desk_h + 115.0)
        mon_scr = s3d.at(s3d.box(f"{name}_mscr", 500.0, 10.0, 280.0), x=-W * 0.08, y=D * 0.22 - 14.0, z=desk_h + 135.0)
        kb = s3d.at(s3d.box(f"{name}_kb", 320.0, 115.0, 14.0), x=-W * 0.08, y=-D * 0.14, z=desk_h)
        for p in (mon_stand, mon_neck, mon_body, kb):
            s3d.material(p, "plastic", color="#1e222a", roughness=0.35)
        s3d.material(mon_scr, "light", color="#60a5fa", emission=2.2)
        return s3d.assembly(name, top, steel, cab, mon_stand, mon_neck, mon_body, mon_scr, kb)

    if kind == "chair":
        wood_c = _hex(accent_color, "#9c6f44")
        seat_c = _hex(color, "#d8cfc4")
        seat_h = 440.0
        back_h = max(360.0, H - seat_h)
        seat = s3d.at(s3d.fillet(s3d.box(f"{name}_seat", W, D, 38.0), r=6.0), z=seat_h - 38.0)
        s3d.material(seat, "fabric", color=seat_c, roughness=0.82)
        lx, ly = W / 2.0 - 26.0, D / 2.0 - 26.0
        fl = s3d.at(s3d.box(f"{name}_fl", 32.0, 32.0, seat_h - 38.0), x=-lx, y=-ly, z=0.0)
        fr = s3d.at(s3d.box(f"{name}_fr", 32.0, 32.0, seat_h - 38.0), x=lx, y=-ly, z=0.0)
        bl = s3d.at(s3d.box(f"{name}_bl", 32.0, 32.0, seat_h + back_h), x=-lx, y=ly, z=0.0)
        br = s3d.at(s3d.box(f"{name}_br", 32.0, 32.0, seat_h + back_h), x=lx, y=ly, z=0.0)
        tr = s3d.at(s3d.box(f"{name}_tr", W - 16.0, 24.0, 74.0), y=ly, z=seat_h + back_h - 82.0)
        mr = s3d.at(s3d.box(f"{name}_mr", W - 36.0, 20.0, 44.0), y=ly, z=seat_h + back_h * 0.45)
        parts = [fl, fr, bl, br, tr, mr]
        for p in parts:
            s3d.material(p, _mat(material, "oak"), color=wood_c, roughness=0.5)
        return s3d.assembly(name, seat, *parts)

    if kind == "sofa":
        fab_c = _hex(color, "#546a76")
        leg_c = _hex(accent_color, "#5a3921")
        leg_h, base_h, arm_w = 120.0, 140.0, 140.0
        base = s3d.at(s3d.fillet(s3d.box(f"{name}_base", W, D, base_h), r=8.0), z=leg_h)
        al = s3d.at(s3d.box(f"{name}_al", arm_w, D, 410.0), x=-W / 2.0 + arm_w / 2.0, z=leg_h + base_h)
        ar = s3d.at(s3d.box(f"{name}_ar", arm_w, D, 410.0), x=W / 2.0 - arm_w / 2.0, z=leg_h + base_h)
        bf = s3d.at(s3d.box(f"{name}_bf", W - 2.0 * arm_w, 150.0, H - leg_h - base_h), y=D / 2.0 - 75.0, z=leg_h + base_h)
        for p in (base, al, ar, bf):
            s3d.material(p, _mat(material, "fabric"), color=fab_c, roughness=0.88)
        iw = W - 2.0 * arm_w - 24.0
        cw = (iw - 24.0) / 3.0
        cush = []
        for idx in range(3):
            cx = -iw / 2.0 + cw / 2.0 + idx * (cw + 12.0)
            sc = s3d.at(s3d.fillet(s3d.box(f"{name}_sc{idx}", cw, D - 175.0, 150.0), r=14.0), x=cx, y=-70.0, z=leg_h + base_h)
            bc = s3d.at(s3d.fillet(s3d.box(f"{name}_bc{idx}", cw - 10.0, 140.0, 320.0), r=18.0), x=cx, y=D / 2.0 - 210.0, z=leg_h + base_h + 140.0)
            s3d.material(sc, "fabric", color=fab_c, roughness=0.85)
            s3d.material(bc, "fabric", color=fab_c, roughness=0.85)
            cush.extend([sc, bc])
        legs = []
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            lg = s3d.at(s3d.cone(f"{name}_l{i}", d=32.0, h=leg_h, d2=48.0), x=sx * (W / 2.0 - 100.0), y=sy * (D / 2.0 - 95.0), z=0.0)
            s3d.material(lg, "walnut", color=leg_c, roughness=0.5)
            legs.append(lg)
        return s3d.assembly(name, base, al, ar, bf, *cush, *legs)

    if kind == "coffee_table":
        top_c = _hex(color, "#c69c6d")
        leg_c = _hex(accent_color, "#5a3b24")
        td = min(W, D)
        leg_h = H - 28.0
        top = s3d.at(s3d.fillet(s3d.cylinder(f"{name}_top", d=td, h=28.0), r=4.0), z=leg_h)
        s3d.material(top, _mat(material, "oak"), color=top_c, roughness=0.42)
        sh = s3d.at(s3d.cylinder(f"{name}_shelf", d=td * 0.74, h=18.0), z=135.0)
        s3d.material(sh, "oak", color=top_c, roughness=0.5)
        legs = []
        rr = td * 0.35
        for i in range(4):
            ang = math.radians(45 + i * 90)
            lg = s3d.at(s3d.cone(f"{name}_l{i}", d=26.0, h=leg_h, d2=36.0), x=rr * math.cos(ang), y=rr * math.sin(ang), z=0.0)
            s3d.material(lg, "walnut", color=leg_c, roughness=0.52)
            legs.append(lg)
        return s3d.assembly(name, top, sh, *legs)

    if kind == "dining_table":
        top_c = _hex(color, "#7c5333")
        leg_c = _hex(accent_color, "#2a2e35")
        leg_h = H - 34.0
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, 34.0), r=4.0), z=leg_h)
        s3d.material(top, _mat(material, "walnut"), color=top_c, roughness=0.45)
        legs = []
        lx, ly = W / 2.0 - 70.0, D / 2.0 - 70.0
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            lg = s3d.at(s3d.cone(f"{name}_l{i}", d=36.0, h=leg_h, d2=50.0), x=sx * lx, y=sy * ly, z=0.0)
            s3d.material(lg, "painted_metal", color=leg_c, roughness=0.45)
            legs.append(lg)
        return s3d.assembly(name, top, *legs)

    if kind == "bookshelf":
        wood_c = _hex(color, "#a67849")
        bt = 24.0
        sl = s3d.at(s3d.box(f"{name}_sl", bt, D, H), x=-W / 2.0 + bt / 2.0, z=0.0)
        sr = s3d.at(s3d.box(f"{name}_sr", bt, D, H), x=W / 2.0 - bt / 2.0, z=0.0)
        bk = s3d.at(s3d.box(f"{name}_bk", W - 2 * bt, 12.0, H - 60.0), y=D / 2.0 - 10.0, z=60.0)
        pl = s3d.at(s3d.box(f"{name}_pl", W - 2 * bt, D - 24.0, 65.0), y=8.0, z=0.0)
        for p in (sl, sr, pl):
            s3d.material(p, _mat(material, "oak"), color=wood_c, roughness=0.5)
        s3d.material(bk, "birch", color="#d8be98", roughness=0.58)
        shelves = []
        books = []
        book_palette = ["#c0564b", "#3b7a75", "#d9a043", "#4a6491", "#8c5b8c", "#e08d5a"]
        uh = H - 65.0 - bt
        for i in range(5):
            sz = 65.0 + i * (uh / 4.0)
            sh = s3d.at(s3d.box(f"{name}_sh{i}", W - 2 * bt, D - 14.0, bt), y=-4.0, z=sz)
            s3d.material(sh, "oak", color=wood_c, roughness=0.48)
            shelves.append(sh)
            if i < 4:
                # Populate shelf with neat colorful books!
                n_b = 5
                for b in range(n_b):
                    bx = -W / 2.0 + bt + 75.0 + b * ((W - 2 * bt - 150.0) / max(n_b - 1, 1))
                    bh = 180.0 + ((i * 3 + b * 2) % 4) * 26.0
                    bk_ob = s3d.at(s3d.box(f"{name}_bk_{i}_{b}", 44.0, D * 0.62, bh), x=bx, y=-10.0, z=sz + bt)
                    s3d.material(bk_ob, "fabric", color=book_palette[(i + b) % len(book_palette)], roughness=0.75)
                    books.append(bk_ob)
        return s3d.assembly(name, sl, sr, bk, pl, *shelves, *books)

    if kind == "nightstand":
        wood_c = _hex(color, "#9e7248")
        body_h = 460.0
        body = s3d.at(s3d.box(f"{name}_body", W, D, body_h - 60.0), z=60.0)
        s3d.material(body, _mat(material, "oak"), color=wood_c, roughness=0.48)
        legs = [
            s3d.at(s3d.cylinder(f"{name}_l{i}", d=30.0, h=60.0), x=sx * (W / 2.0 - 45.0), y=sy * (D / 2.0 - 45.0), z=0.0)
            for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1)
        ]
        for lg in legs:
            s3d.material(lg, "walnut", color="#5a3b22", roughness=0.55)
        # Warm glowing bedside lamp on top!
        lbase = s3d.at(s3d.cylinder(f"{name}_lb", d=120.0, h=30.0), z=body_h)
        lstem = s3d.at(s3d.cylinder(f"{name}_ls", d=22.0, h=110.0), z=body_h + 30.0)
        lshade = s3d.at(s3d.cone(f"{name}_lsh", d=190.0, h=145.0, d2=120.0), z=body_h + 120.0)
        s3d.material(lbase, "ceramic", color="#3a4c52", roughness=0.35)
        s3d.material(lstem, "brass", color="#cba34c", roughness=0.3)
        s3d.material(lshade, "light", color="#ffdfa3", emission=3.8)
        return s3d.assembly(name, body, *legs, lbase, lstem, lshade)

    if kind == "wardrobe":
        wood_c = _hex(color, "#a37b52")
        body = s3d.at(s3d.box(f"{name}_body", W, D, H - 70.0), z=70.0)
        pl = s3d.at(s3d.box(f"{name}_pl", W - 30.0, D - 30.0, 70.0), z=0.0)
        s3d.material(body, _mat(material, "oak"), color=wood_c, roughness=0.48)
        s3d.material(pl, "walnut", color="#68472b", roughness=0.55)
        h1 = s3d.at(s3d.cylinder(f"{name}_h1", d=18.0, h=180.0), x=-36.0, y=-D / 2.0 - 18.0, z=H * 0.48)
        h2 = s3d.at(s3d.cylinder(f"{name}_h2", d=18.0, h=180.0), x=36.0, y=-D / 2.0 - 18.0, z=H * 0.48)
        for p in (h1, h2):
            s3d.material(p, "brass", color="#cca54d", roughness=0.28)
        return s3d.assembly(name, body, pl, h1, h2)

    if kind == "tv_stand":
        wood_c = _hex(color, "#5c4330")
        cons_h = 460.0
        cons = s3d.at(s3d.box(f"{name}_cons", W, D, cons_h - 80.0), z=80.0)
        s3d.material(cons, _mat(material, "walnut"), color=wood_c, roughness=0.48)
        legs = [
            s3d.at(s3d.cylinder(f"{name}_l{i}", d=30.0, h=80.0), x=sx * (W / 2.0 - 80.0), y=sy * (D / 2.0 - 60.0), z=0.0)
            for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1)
        ]
        for lg in legs:
            s3d.material(lg, "painted_metal", color="#22252b", roughness=0.4)
        tv_w = W * 0.80
        tv_base = s3d.at(s3d.box(f"{name}_tvb", 260.0, 150.0, 22.0), z=cons_h)
        tv_frame = s3d.at(s3d.box(f"{name}_tvf", tv_w, 34.0, 540.0), z=cons_h + 45.0)
        tv_scr = s3d.at(s3d.box(f"{name}_tvs", tv_w - 36.0, 10.0, 500.0), y=-17.0, z=cons_h + 65.0)
        for p in (tv_base, tv_frame):
            s3d.material(p, "plastic", color="#181b20", roughness=0.35)
        s3d.material(tv_scr, "light", color="#38bdf8", emission=1.6)
        return s3d.assembly(name, cons, *legs, tv_base, tv_frame, tv_scr)

    if kind == "floor_lamp":
        shade_c = "#ffe7ba"
        base = s3d.cylinder(f"{name}_base", d=min(W, 280.0), h=28.0)
        pole = s3d.at(s3d.cylinder(f"{name}_pole", d=22.0, h=H - 220.0), z=28.0)
        shade = s3d.at(s3d.cone(f"{name}_shade", d=min(W, 350.0), h=240.0, d2=min(W, 350.0) * 0.65), z=H - 260.0)
        s3d.material(base, "marble", color="#2d333a", roughness=0.35)
        s3d.material(pole, "brass", color="#cca54c", roughness=0.28)
        s3d.material(shade, "light", color=shade_c, emission=4.2)
        return s3d.assembly(name, base, pole, shade)

    if kind == "potted_plant":
        pot_c = "#c77452"
        leaf_c = "#3f824d"
        pot = s3d.cone(f"{name}_pot", d=W * 0.58, h=260.0, d2=W * 0.80)
        soil = s3d.at(s3d.cylinder(f"{name}_soil", d=W * 0.72, h=25.0), z=235.0)
        s3d.material(pot, "ceramic", color=pot_c, roughness=0.45)
        s3d.material(soil, "walnut", color="#4a3728", roughness=0.9)
        leaves = []
        # Sculpted layered bush + stems for rich isometric foliage
        trunk = s3d.at(s3d.cylinder(f"{name}_stem", d=28.0, h=H * 0.42), z=250.0)
        s3d.material(trunk, "oak", color="#5a4332", roughness=0.8)
        leaves.append(trunk)
        for i in range(6):
            ang = math.radians(i * 60)
            rad = W * 0.22
            lz = 360.0 + (i % 3) * 115.0
            lf = s3d.at(s3d.sphere(f"{name}_lf{i}", d=W * 0.48), x=rad * math.cos(ang), y=rad * math.sin(ang), z=lz)
            s3d.material(lf, "fabric", color=leaf_c if i % 2 == 0 else "#2f643b", roughness=0.72)
            leaves.append(lf)
        crown = s3d.at(s3d.sphere(f"{name}_crown", d=W * 0.52), z=H - W * 0.28)
        s3d.material(crown, "fabric", color="#4e945a", roughness=0.7)
        leaves.append(crown)
        return s3d.assembly(name, pot, soil, *leaves)

    if kind == "rug":
        rug_c = _hex(color, "#e3d4be")
        ob = s3d.at(s3d.fillet(s3d.box(f"{name}_rug", W, D, 14.0), r=5.0), z=1.0)
        s3d.material(ob, "fabric", color=rug_c, roughness=0.95)
        return s3d.assembly(name, ob)

    if kind == "round_rug":
        rug_c = _hex(color, "#e3d4be")
        rd = min(W, D)
        ob = s3d.at(s3d.cylinder(f"{name}_rrug", d=rd, h=14.0), z=1.0)
        s3d.material(ob, "fabric", color=rug_c, roughness=0.95)
        return s3d.assembly(name, ob)

    # Fallback simple accent block
    ob = s3d.box(name, W, D, H)
    s3d.material(ob, "oak", color=_hex(color, "#b58555"))
    return s3d.assembly(name, ob)


def build_room_from_layout(layout: dict[str, Any]) -> Any:
    """Compile a full Local-LLM-generated Scene Layout dict into a single sand3d assembly."""
    room = layout.get("room") or {}
    room_w = float(room.get("width_mm", 3600.0))
    room_d = float(room.get("depth_mm", 3600.0))
    wall_h = float(room.get("height_mm", 2350.0))
    mood = str(room.get("lighting", "cozy")).lower()

    shell = build_room_shell(
        room_w=room_w,
        room_d=room_d,
        wall_h=wall_h,
        wall_color=room.get("wall_color", "#f3ead8"),
        floor_color=room.get("floor_color", "#c59868"),
        floor_material=room.get("floor_material", "oak"),
        trim_color=room.get("trim_color", "#e8dcc6"),
        accent_light_color=room.get("window_light_color", "#ffe4b5"),
        window_wall=str(room.get("window_wall", "back")),
        neon_strip=bool(room.get("neon_strip", "neon" in mood or "gamer" in mood)),
        neon_color=room.get("neon_color", "#8b5cf6"),
    )

    placed_parts = [shell]
    for idx, item in enumerate(layout.get("items") or [], 1):
        kind = str(item.get("type", "")).strip().lower()
        if kind not in ASSET_CATALOG:
            continue
        name = str(item.get("name") or f"{kind}_{idx}")
        ob = build_asset(
            kind,
            name,
            w=item.get("w_mm"),
            d=item.get("d_mm"),
            h=item.get("h_mm"),
            color=item.get("color"),
            accent_color=item.get("accent_color"),
            material=item.get("material"),
        )
        x = float(item.get("x_mm", 0.0))
        y = float(item.get("y_mm", 0.0))
        z = float(item.get("z_mm", 0.0))
        yaw = float(item.get("yaw_deg", 0.0))
        placed_parts.append(s3d.at(ob, x=x, y=y, z=z, rz=yaw))

    return s3d.assembly("isometric_room_scene", *placed_parts)
