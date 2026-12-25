"""Modular High-Craft Parametric Isometric 3D Room Shells & Canonical Furniture Primitives (`sand3d 1.7.0`).

Coordinate Convention (strictly standardized & verified against Blender / sand3d right-hand rule):
  - Units: millimeters (1 m = 1000 mm).
  - Room floor spans X in [-room_w/2, +room_w/2], Y in [-room_d/2, +room_d/2], floor top at Z = 0.0.
  - Cutaway Isometric Diorama Walls:
      * Back Wall along Y = +room_d/2 (inner face at Y = +room_d/2, extends outward to +room_d/2 + wall_t)
      * Left Wall along X = -room_w/2 (inner face at X = -room_w/2, extends outward to -room_w/2 - wall_t)
      * Front (-Y) and Right (+X) are open cutaway sides for unobstructed Isometric camera view.
  - Every furniture/prop module is built centered at (0, 0) in X/Y with bottom strictly at Z = 0.0,
    and its canonical FRONT faces -Y:
      * yaw =   0 deg -> front faces -Y (backs onto Back Wall +Y, faces into room)
      * yaw =  90 deg -> front faces +X (backs onto Left Wall -X, faces into room)
      * yaw = 180 deg -> front faces +Y (faces Back Wall +Y, e.g. student desks facing chalkboard)
      * yaw = 270 deg -> front faces -X (faces Left Wall -X, e.g. chair facing left-wall workbench)

E20 Track B v2 Upgrades:
  1. Theme-Adaptive Architectural Shells (`classroom`, `garage`, `library`, `bedroom`, `cafe`, `studio`, `default`)
     — eliminates the single hardcoded wall art frame & residential window collision bug!
  2. Expanded 32-asset Canonical Multi-Part Furniture & Tabletop Prop Library (`teacher_desk`, `student_desk`,
     `student_chair`, `chalkboard`, `whiteboard`, `workbench`, `tool_cabinet`, `library_bookshelf` double-sided,
     `reading_table`, `study_chair`, `shelving_rack`, `oil_barrel`, `air_compressor`, `workshop_stool`,
     `cafe_counter`, `bar_stool`, `laptop`, `stacked_books`, `toolbox`, `desk_lamp`, `coffee_mug`, `globe`,
     plus all 14 original modules preserved 100% backward-compatible).
"""
from __future__ import annotations

import math
from typing import Any

try:
    import sand3d as s3d
except ImportError:
    s3d = None  # Allows importing ASSET_CATALOG & theme metadata inside wepm-mlx/mesh3d without bpy/sand3d

VALID_MATERIALS = {
    "oak", "walnut", "pine", "birch", "steel", "brushed_steel", "chrome", "aluminium",
    "brass", "copper", "painted_metal", "plastic", "glossy_plastic", "rubber",
    "glass", "ceramic", "fabric", "velvet", "leather", "marble", "concrete", "light",
}

SUPPORTED_THEMES = ("classroom", "garage", "library", "bedroom", "cafe", "studio", "default")

THEME_PRESETS: dict[str, dict[str, Any]] = {
    "classroom": {
        "lighting": "daylight",
        "wall_color": "#f1eee6",
        "floor_color": "#cfa97a",
        "floor_material": "birch",
        "trim_color": "#a87e52",
        "window_light_color": "#fff4dc",
        "window_wall": "left",
        "neon_strip": False,
        "wall_art": False,
        "board_type": "chalkboard",
    },
    "garage": {
        "lighting": "daylight",
        "wall_color": "#c3cad2",
        "floor_color": "#7c828a",
        "floor_material": "concrete",
        "trim_color": "#58606a",
        "window_light_color": "#f4f8ff",
        "window_wall": "none",
        "neon_strip": False,
        "wall_art": False,
    },
    "library": {
        "lighting": "cozy",
        "wall_color": "#ede1cd",
        "floor_color": "#a97748",
        "floor_material": "oak",
        "trim_color": "#7b5332",
        "window_light_color": "#ffe6bc",
        "window_wall": "left",
        "neon_strip": False,
        "wall_art": False,
    },
    "bedroom": {
        "lighting": "cozy",
        "wall_color": "#f3ead8",
        "floor_color": "#c59868",
        "floor_material": "oak",
        "trim_color": "#e4d4bc",
        "window_light_color": "#ffe4b5",
        "window_wall": "back",
        "neon_strip": False,
        "wall_art": True,
    },
    "cafe": {
        "lighting": "cozy",
        "wall_color": "#eedfd0",
        "floor_color": "#946447",
        "floor_material": "walnut",
        "trim_color": "#6b4730",
        "window_light_color": "#ffe8c2",
        "window_wall": "left",
        "neon_strip": False,
        "wall_art": False,
    },
    "studio": {
        "lighting": "gamer",
        "wall_color": "#2b3240",
        "floor_color": "#5b4432",
        "floor_material": "walnut",
        "trim_color": "#3d4657",
        "window_light_color": "#93c5fd",
        "window_wall": "none",
        "neon_strip": True,
        "neon_color": "#7c3aed",
        "wall_art": False,
    },
    "default": {
        "lighting": "cozy",
        "wall_color": "#f3ead8",
        "floor_color": "#c59868",
        "floor_material": "oak",
        "trim_color": "#e8dcc6",
        "window_light_color": "#ffe4b5",
        "window_wall": "back",
        "neon_strip": False,
        "wall_art": False,
    },
}


def infer_room_theme(prompt: str | None, explicit_theme: str | None = None) -> str:
    """Resolve canonical room shell theme from explicit tag or bilingual Thai/English prompt.

    Two-tier precedence avoids prop-noun hijacking (e.g., "ร้านกาแฟ...และชั้นหนังสือ" stays `cafe`,
    not `library` just because it mentions a bookshelf!).
    """
    if explicit_theme:
        t = explicit_theme.strip().lower()
        if t in SUPPORTED_THEMES and t != "default":
            return t
    p = (prompt or "").lower()
    # Tier 1: Explicit room-type nouns (highest priority)
    tier1: list[tuple[str, tuple[str, ...]]] = [
        ("classroom", ("classroom", "school", "lecture hall", "ห้องเรียน", "โรงเรียน")),
        ("garage", ("garage", "workshop", "mechanic", "auto shop", "โรงรถ", "อู่ซ่อมรถ", "อู่", "ห้องช่าง")),
        ("cafe", ("cafe", "café", "coffee shop", "coffeehouse", "bakery", "barista", "คาเฟ่", "ร้านกาแฟ", "ร้านเบเกอรี่", "บาร์กาแฟ")),
        ("library", ("library", "reading room", "study hall", "bookshop", "bookstore", "ห้องสมุด", "ห้องอ่านหนังสือ")),
        ("bedroom", ("bedroom", "bed room", "dorm", "master suite", "guest room", "ห้องนอน", "หอพัก")),
        ("studio", ("studio", "home office", "gamer room", "gaming room", "music room", "rehearsal", "creative room", "สตูดิโอ", "ห้องทำงาน", "ออฟฟิศ", "ห้องเกม", "ห้องซ้อมดนตรี")),
    ]
    for theme_name, keywords in tier1:
        if any(k in p for k in keywords):
            return theme_name
    # Tier 2: Secondary characteristic prop/mood cues when no explicit room noun is present
    tier2: list[tuple[str, tuple[str, ...]]] = [
        ("classroom", ("chalkboard", "whiteboard", "student desk", "กระดานดำ", "กระดานไวท์บอร์ด", "กระดาน", "โต๊ะนักเรียน")),
        ("garage", ("workbench", "tool cabinet", "ช่าง", "ซ่อมรถ", "โต๊ะช่าง")),
        ("cafe", ("espresso", "กาแฟ")),
        ("library", ("ชั้นหนังสือ",)),
        ("studio", ("gamer", "gaming", "cyber", "neon", "streaming", "office", "workspace", "music", "เกมเมอร์", "ดนตรี", "นีออน")),
        ("bedroom", ("เตียงนอน",)),
    ]
    for theme_name, keywords in tier2:
        if any(k in p for k in keywords):
            return theme_name
    return "default"


# Default bounding sizes (w, d, h in mm) and placement metadata for Spatial Verifier + Catalog
ASSET_CATALOG: dict[str, dict[str, Any]] = {
    # --- Original 14 modules (100% backward compatible) ---
    "bed": {"w": 1500, "d": 1950, "h": 920, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "Platform bed with headboard, mattress, duvet & 2 pillows"},
    "desk": {"w": 1350, "d": 680, "h": 1150, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 750, "desc": "Modern desk with drawers, computer monitor & keyboard"},
    "chair": {"w": 480, "d": 480, "h": 860, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Wooden/fabric chair with cushion & slatted backrest"},
    "sofa": {"w": 1750, "d": 820, "h": 800, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "3-seater cozy sofa with armrests, cushions & back pillows"},
    "coffee_table": {"w": 780, "d": 780, "h": 420, "walkable": False, "wall_prefer": False, "tabletop": False, "surface_h": 420, "desc": "Round coffee table with lower shelf & 4 tapered legs"},
    "dining_table": {"w": 1200, "d": 740, "h": 750, "walkable": False, "wall_prefer": False, "tabletop": False, "surface_h": 750, "desc": "Rectangular dining table with apron & 4 legs"},
    "bookshelf": {"w": 920, "d": 340, "h": 1760, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "5-tier wooden wall bookcase packed with colorful books"},
    "nightstand": {"w": 460, "d": 420, "h": 740, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 460, "desc": "Bedside nightstand with 2 drawers & glowing table lamp"},
    "wardrobe": {"w": 960, "d": 540, "h": 1820, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "Tall 2-door wooden wardrobe with brass handles"},
    "tv_stand": {"w": 1400, "d": 420, "h": 1080, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 460, "desc": "Low media console with drawers & widescreen TV"},
    "floor_lamp": {"w": 360, "d": 360, "h": 1580, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Tall studio standing floor lamp with warm glowing shade"},
    "potted_plant": {"w": 380, "d": 380, "h": 880, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Ceramic planter pot with layered lush indoor foliage"},
    "rug": {"w": 1600, "d": 1200, "h": 16, "walkable": True, "wall_prefer": False, "tabletop": False, "desc": "Soft woven floor rug (walkable; furniture may sit on top)"},
    "round_rug": {"w": 1350, "d": 1350, "h": 16, "walkable": True, "wall_prefer": False, "tabletop": False, "desc": "Soft circular floor rug (walkable; furniture may sit on top)"},
    # --- E20 v2 Canonical Furniture Modules ---
    "teacher_desk": {"w": 1360, "d": 700, "h": 760, "walkable": False, "wall_prefer": False, "tabletop": False, "surface_h": 760, "desc": "Executive oak teacher desk with front modesty panel & 3-drawer pedestal"},
    "student_desk": {"w": 680, "d": 500, "h": 730, "walkable": False, "wall_prefer": False, "tabletop": False, "surface_h": 730, "desc": "Classroom student desk with tubular steel legs, birch top & book cubby"},
    "student_chair": {"w": 430, "d": 440, "h": 780, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Classroom student chair with steel frame & contoured birch seat/back"},
    "whiteboard": {"w": 1450, "d": 380, "h": 1750, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "Rolling aluminum-frame whiteboard stand with marker tray & markers"},
    "chalkboard": {"w": 1550, "d": 380, "h": 1780, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "Freestanding oak-framed green classroom chalkboard with chalk ledge"},
    "workbench": {"w": 1480, "d": 680, "h": 860, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 860, "desc": "Heavy butcher-block garage workbench with steel legs, lower shelf & vise"},
    "tool_cabinet": {"w": 880, "d": 500, "h": 980, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 980, "desc": "Rolling red mechanic tool cabinet with 5 beveled drawers & casters"},
    "library_bookshelf": {"w": 1240, "d": 460, "h": 1480, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Freestanding double-sided oak library aisle bookcase filled on both faces"},
    "reading_table": {"w": 1560, "d": 840, "h": 750, "walkable": False, "wall_prefer": False, "tabletop": False, "surface_h": 750, "desc": "Warm walnut library reading table with chamfered top, apron & tapered legs"},
    "study_chair": {"w": 490, "d": 500, "h": 840, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Library study chair with oak frame, leather seat cushion & curved backrest"},
    "shelving_rack": {"w": 1080, "d": 420, "h": 1680, "walkable": False, "wall_prefer": True, "tabletop": False, "desc": "Heavy-duty charcoal steel garage rack stocked with storage bins & cans"},
    "oil_barrel": {"w": 560, "d": 560, "h": 880, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Centered 55-gallon ribbed industrial steel oil drum with top bung caps"},
    "air_compressor": {"w": 720, "d": 400, "h": 650, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Portable wheeled garage air compressor with horizontal tank & motor head"},
    "workshop_stool": {"w": 400, "d": 400, "h": 650, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Tubular steel garage swivel stool with foot ring & padded vinyl seat"},
    "cafe_counter": {"w": 1650, "d": 680, "h": 1020, "walkable": False, "wall_prefer": True, "tabletop": False, "surface_h": 1020, "desc": "Wood-slat cafe espresso bar counter with marble top & espresso machine"},
    "bar_stool": {"w": 390, "d": 390, "h": 740, "walkable": False, "wall_prefer": False, "tabletop": False, "desc": "Cafe bar stool with walnut seat, dark steel legs & brass footrail"},
    # --- E20 v2 Canonical Tabletop Props (strictly flat on Z=0, never standing vertically!) ---
    "laptop": {"w": 340, "d": 240, "h": 215, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Open brushed-aluminum laptop with dark keyboard & glowing display"},
    "stacked_books": {"w": 250, "d": 185, "h": 115, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Neat horizontal stack of 4 hardcover books lying flat with colored spines"},
    "toolbox": {"w": 420, "d": 210, "h": 225, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Red steel mechanic cantilever toolbox with silver latches & carry handle"},
    "desk_lamp": {"w": 220, "d": 200, "h": 370, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Brass & emerald-green glass banker desk lamp with warm glowing bulb"},
    "coffee_mug": {"w": 105, "d": 88, "h": 102, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Ceramic coffee mug with handle and dark espresso surface"},
    "globe": {"w": 210, "d": 210, "h": 300, "walkable": False, "wall_prefer": False, "tabletop": True, "desc": "Turned walnut desk globe with brass meridian arc & tilted blue sphere"},
}


def _mat(kind: str | None, fallback: str) -> str:
    k = (kind or "").strip().lower()
    return k if k in VALID_MATERIALS else fallback


def _hex(color: str | None, fallback: str) -> str:
    c = (color or "").strip()
    if len(c) == 7 and c.startswith("#"):
        return c.lower()
    return fallback


def _add_window_on_back(
    back_wall: Any,
    parts: list[Any],
    *,
    wx: float,
    win_w: float,
    win_h: float,
    win_z: float,
    room_d: float,
    wall_t: float,
    trim_color: str,
    light_color: str,
    name_prefix: str = "win_b",
    mullion_cols: int = 2,
    mullion_rows: int = 2,
    emission: float = 2.6,
) -> Any:
    wy = room_d / 2.0 + wall_t / 2.0
    cut = s3d.at(s3d.box(f"{name_prefix}_cut", win_w, wall_t * 2.4, win_h), x=wx, y=wy, z=win_z)
    back_wall = s3d.cut(back_wall, cut)
    sill = s3d.at(s3d.box(f"{name_prefix}_sill", win_w + 130.0, wall_t + 75.0, 44.0), x=wx, y=wy - 18.0, z=win_z - 36.0)
    hdr = s3d.at(s3d.box(f"{name_prefix}_hdr", win_w + 110.0, wall_t + 44.0, 42.0), x=wx, y=wy, z=win_z + win_h)
    fl = s3d.at(s3d.box(f"{name_prefix}_fl", 36.0, wall_t + 26.0, win_h), x=wx - win_w / 2.0 + 18.0, y=wy, z=win_z)
    fr = s3d.at(s3d.box(f"{name_prefix}_fr", 36.0, wall_t + 26.0, win_h), x=wx + win_w / 2.0 - 18.0, y=wy, z=win_z)
    frame_parts = [sill, hdr, fl, fr]
    for ci in range(1, mullion_cols):
        mx = wx - win_w / 2.0 + ci * (win_w / mullion_cols)
        frame_parts.append(s3d.at(s3d.box(f"{name_prefix}_mv_{ci}", 30.0, 48.0, win_h), x=mx, y=room_d / 2.0 + wall_t * 0.45, z=win_z))
    for ri in range(1, mullion_rows):
        mz = win_z + ri * (win_h / mullion_rows)
        frame_parts.append(s3d.at(s3d.box(f"{name_prefix}_mh_{ri}", win_w, 48.0, 30.0), x=wx, y=room_d / 2.0 + wall_t * 0.45, z=mz))
    for p in frame_parts:
        s3d.material(p, "oak", color=trim_color, roughness=0.45)
    pane = s3d.at(s3d.box(f"{name_prefix}_glass", win_w - 24.0, 14.0, win_h - 24.0), x=wx, y=room_d / 2.0 + wall_t * 0.62, z=win_z + 12.0)
    s3d.material(pane, "light", color=light_color, emission=emission)
    parts.extend(frame_parts)
    parts.append(pane)
    return back_wall


def _add_window_on_left(
    left_wall: Any,
    parts: list[Any],
    *,
    wy: float,
    win_w: float,
    win_h: float,
    win_z: float,
    room_w: float,
    wall_t: float,
    trim_color: str,
    light_color: str,
    name_prefix: str = "win_l",
    mullion_cols: int = 2,
    mullion_rows: int = 2,
    emission: float = 2.6,
) -> Any:
    wx = -room_w / 2.0 - wall_t / 2.0
    cut = s3d.at(s3d.box(f"{name_prefix}_cut", wall_t * 2.4, win_w, win_h), x=wx, y=wy, z=win_z)
    left_wall = s3d.cut(left_wall, cut)
    sill = s3d.at(s3d.box(f"{name_prefix}_sill", wall_t + 75.0, win_w + 130.0, 44.0), x=wx + 18.0, y=wy, z=win_z - 36.0)
    hdr = s3d.at(s3d.box(f"{name_prefix}_hdr", wall_t + 44.0, win_w + 110.0, 42.0), x=wx, y=wy, z=win_z + win_h)
    fl = s3d.at(s3d.box(f"{name_prefix}_fl", wall_t + 26.0, 36.0, win_h), x=wx, y=wy - win_w / 2.0 + 18.0, z=win_z)
    fr = s3d.at(s3d.box(f"{name_prefix}_fr", wall_t + 26.0, 36.0, win_h), x=wx, y=wy + win_w / 2.0 - 18.0, z=win_z)
    frame_parts = [sill, hdr, fl, fr]
    for ci in range(1, mullion_cols):
        my = wy - win_w / 2.0 + ci * (win_w / mullion_cols)
        frame_parts.append(s3d.at(s3d.box(f"{name_prefix}_mv_{ci}", 48.0, 30.0, win_h), x=-room_w / 2.0 - wall_t * 0.45, y=my, z=win_z))
    for ri in range(1, mullion_rows):
        mz = win_z + ri * (win_h / mullion_rows)
        frame_parts.append(s3d.at(s3d.box(f"{name_prefix}_mh_{ri}", 48.0, win_w, 30.0), x=-room_w / 2.0 - wall_t * 0.45, y=wy, z=mz))
    for p in frame_parts:
        s3d.material(p, "oak", color=trim_color, roughness=0.45)
    pane = s3d.at(s3d.box(f"{name_prefix}_glass", 14.0, win_w - 24.0, win_h - 24.0), x=-room_w / 2.0 - wall_t * 0.62, y=wy, z=win_z + 12.0)
    s3d.material(pane, "light", color=light_color, emission=emission)
    parts.extend(frame_parts)
    parts.append(pane)
    return left_wall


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
    theme: str = "default",
    wall_art: bool | None = None,
    board_type: str = "chalkboard",
) -> Any:
    """Build Theme-Adaptive Cutaway Isometric Diorama Room shell (top of floor strictly at Z = 0.0).

    Themes:
      - `classroom`: wide green chalkboard/whiteboard + chalk tray + wall clock + twin daylight windows on Left Wall
      - `garage`: corrugated steel roller shutter door on Back Wall + bare concrete slab & safety stripes + pegboard + overhead shop light
      - `library`: warm paneled wood wainscoting + tall mullioned Georgian windows on Left Wall + brass wall sconces
      - `cafe`: vertical oak slat accent wall + hanging chalkboard menu + pendant lamps + tiled floor
      - `studio`: acoustic slat wall panels + subtle LED cove lighting
      - `bedroom`: cozy plaster walls + back daylight window + optional cleanly positioned framed wall art
      - `default`: clean minimal cutaway room (no colliding picture frame unless `wall_art=True`)
    """
    th = (theme or "default").strip().lower()
    if th not in SUPPORTED_THEMES:
        th = "default"

    parts: list[Any] = []
    f_mat = _mat(floor_material, "concrete" if th == "garage" else "oak")
    f_col = _hex(floor_color, THEME_PRESETS[th]["floor_color"])
    w_col = _hex(wall_color, THEME_PRESETS[th]["wall_color"])
    t_col = _hex(trim_color, THEME_PRESETS[th]["trim_color"])
    light_col = _hex(accent_light_color, THEME_PRESETS[th]["window_light_color"])

    total_w = room_w + wall_t
    total_d = room_d + wall_t
    cx = -wall_t / 2.0
    cy = wall_t / 2.0

    # 1. Diorama base plinth + floor slab (top surface strictly at Z = 0.0!)
    plinth_col = "#3b4048" if th in ("garage", "studio") else "#5a3f2b"
    plinth_mat = "concrete" if th == "garage" else "walnut"
    plinth = s3d.at(s3d.box("diorama_plinth", total_w + 90.0, total_d + 90.0, floor_t * 0.58), x=cx, y=cy, z=-floor_t * 1.58)
    s3d.material(plinth, plinth_mat, color=plinth_col, roughness=0.72)
    parts.append(plinth)

    floor_slab = s3d.at(s3d.box("room_floor", total_w, total_d, floor_t), x=cx, y=cy, z=-floor_t)
    s3d.material(floor_slab, f_mat, color=f_col, roughness=0.68 if f_mat == "concrete" else 0.46)
    parts.append(floor_slab)

    # Floor surface detailing matched to theme
    if th == "garage":
        # Concrete expansion-joint grid (3x3) + yellow safety floor bay stripes near right/back bay
        for gi in range(1, 3):
            px = -room_w / 2.0 + gi * (room_w / 3.0)
            py = -room_d / 2.0 + gi * (room_d / 3.0)
            jx = s3d.at(s3d.box(f"floor_joint_x_{gi}", 6.0, room_d - 30.0, 2.0), x=px, y=0.0, z=0.0)
            jy = s3d.at(s3d.box(f"floor_joint_y_{gi}", room_w - 30.0, 6.0, 2.0), x=0.0, y=py, z=0.0)
            for p in (jx, jy):
                s3d.material(p, "concrete", color="#5d636b", roughness=0.85)
            parts.extend([jx, jy])
        # Subtle painted yellow workshop bay guide lines near garage door apron
        stripe_l = s3d.at(s3d.box("garage_bay_line_l", 42.0, room_d * 0.56, 2.2), x=room_w * 0.02, y=room_d * 0.16, z=0.5)
        stripe_r = s3d.at(s3d.box("garage_bay_line_r", 42.0, room_d * 0.56, 2.2), x=room_w * 0.44, y=room_d * 0.16, z=0.5)
        stripe_f = s3d.at(s3d.box("garage_bay_line_f", room_w * 0.44, 42.0, 2.2), x=room_w * 0.23, y=-room_d * 0.12, z=0.5)
        for p in (stripe_l, stripe_r, stripe_f):
            s3d.material(p, "painted_metal", color="#e0a82e", roughness=0.55)
        parts.extend([stripe_l, stripe_r, stripe_f])
    elif th == "cafe":
        # Warm ceramic tile grid
        step = 480.0
        nx = max(4, int(room_w // step))
        ny = max(4, int(room_d // step))
        for i in range(1, nx):
            px = -room_w / 2.0 + i * (room_w / nx)
            g = s3d.at(s3d.box(f"tile_x_{i}", 5.0, room_d - 20.0, 2.0), x=px, y=0.0, z=0.0)
            s3d.material(g, "concrete", color="#5e4332", roughness=0.8)
            parts.append(g)
        for j in range(1, ny):
            py = -room_d / 2.0 + j * (room_d / ny)
            g = s3d.at(s3d.box(f"tile_y_{j}", room_w - 20.0, 5.0, 2.0), x=0.0, y=py, z=0.0)
            s3d.material(g, "concrete", color="#5e4332", roughness=0.8)
            parts.append(g)
    else:
        # Realistic wood plank grooves
        n_planks = max(7, int(room_d // 340))
        step_y = room_d / n_planks
        seam_col = "#8c653e" if th != "studio" else "#3a2b1e"
        for i in range(1, n_planks):
            py = -room_d / 2.0 + i * step_y
            seam = s3d.at(s3d.box(f"floor_seam_{i}", room_w - 20.0, 4.5, 2.0), x=0.0, y=py, z=0.0)
            s3d.material(seam, "walnut", color=seam_col, roughness=0.72)
            parts.append(seam)

    # 2. Primary Back Wall (+Y) & Left Wall (-X)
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

    # 3. Theme-Specific Architectural Features (NO colliding picture frame!)
    if th == "classroom":
        # Twin tall daylight windows along Left Wall (-X), high sill (900mm) so side furniture never blocks light
        win_w = min(1050.0, room_d * 0.28)
        win_h = min(1150.0, wall_h - 1100.0)
        left_wall = _add_window_on_left(
            left_wall, parts, wy=room_d * 0.20, win_w=win_w, win_h=win_h, win_z=920.0,
            room_w=room_w, wall_t=wall_t, trim_color="#e8e3d9", light_color=light_col,
            name_prefix="cls_win1", mullion_cols=2, mullion_rows=2, emission=3.0,
        )
        left_wall = _add_window_on_left(
            left_wall, parts, wy=-room_d * 0.22, win_w=win_w, win_h=win_h, win_z=920.0,
            room_w=room_w, wall_t=wall_t, trim_color="#e8e3d9", light_color=light_col,
            name_prefix="cls_win2", mullion_cols=2, mullion_rows=2, emission=3.0,
        )
        # Wide architectural green chalkboard (or whiteboard) centered on Back Wall (+Y)
        cb_w = min(2450.0, room_w * 0.58)
        cb_h = 1040.0
        cb_z = 920.0
        cb_x = room_w * 0.04
        by_face = room_d / 2.0
        is_wb = (board_type or "").lower() == "whiteboard"
        board_surface = s3d.at(s3d.box("classroom_board_surf", cb_w, 22.0, cb_h), x=cb_x, y=by_face - 12.0, z=cb_z)
        s3d.material(
            board_surface,
            "glossy_plastic" if is_wb else "concrete",
            color="#f4f6f8" if is_wb else "#214635",
            roughness=0.18 if is_wb else 0.78,
        )
        frame_mat = "aluminium" if is_wb else "oak"
        frame_col = "#b8c0c8" if is_wb else "#9b6b3f"
        ft = 42.0
        f_top = s3d.at(s3d.box("cb_ft", cb_w + 2 * ft, 38.0, ft), x=cb_x, y=by_face - 19.0, z=cb_z + cb_h)
        f_bot = s3d.at(s3d.box("cb_fb", cb_w + 2 * ft, 38.0, ft), x=cb_x, y=by_face - 19.0, z=cb_z - ft)
        f_l = s3d.at(s3d.box("cb_fl", ft, 38.0, cb_h + 2 * ft), x=cb_x - cb_w / 2.0 - ft / 2.0, y=by_face - 19.0, z=cb_z - ft)
        f_r = s3d.at(s3d.box("cb_fr", ft, 38.0, cb_h + 2 * ft), x=cb_x + cb_w / 2.0 + ft / 2.0, y=by_face - 19.0, z=cb_z - ft)
        tray = s3d.at(s3d.box("cb_tray", cb_w * 0.88, 72.0, 22.0), x=cb_x, y=by_face - 48.0, z=cb_z - ft - 8.0)
        for p in (f_top, f_bot, f_l, f_r):
            s3d.material(p, frame_mat, color=frame_col, roughness=0.4)
        s3d.material(tray, "aluminium", color="#b8c0c8", roughness=0.32)
        # Chalk sticks + felt eraser resting on chalk tray
        eraser = s3d.at(s3d.box("cb_eraser", 120.0, 44.0, 34.0), x=cb_x - cb_w * 0.28, y=by_face - 50.0, z=cb_z - ft + 14.0)
        s3d.material(eraser, "walnut", color="#5a3a22", roughness=0.6)
        chalk1 = s3d.at(s3d.box("cb_chalk1", 72.0, 14.0, 14.0), x=cb_x + 90.0, y=by_face - 54.0, z=cb_z - ft + 14.0)
        chalk2 = s3d.at(s3d.box("cb_chalk2", 68.0, 14.0, 14.0), x=cb_x + 190.0, y=by_face - 54.0, z=cb_z - ft + 14.0)
        s3d.material(chalk1, "ceramic", color="#f8fafc" if not is_wb else "#2563eb", roughness=0.5)
        s3d.material(chalk2, "ceramic", color="#fde047" if not is_wb else "#dc2626", roughness=0.5)
        # Subtle ruled writing lines on chalkboard for visual crispness
        line_parts = []
        for li, (lx, lz, lw) in enumerate([(-420, cb_z + 780, 680), (-360, cb_z + 650, 520), (380, cb_z + 720, 620), (310, cb_z + 580, 480)]):
            if abs(lx) + lw / 2.0 < cb_w * 0.45:
                ln = s3d.at(s3d.box(f"cb_line_{li}", lw, 4.0, 14.0), x=cb_x + lx, y=by_face - 25.0, z=lz)
                s3d.material(ln, "ceramic", color="#cbd5e1" if not is_wb else "#3b82f6", roughness=0.7)
                line_parts.append(ln)
        # Classroom round wall clock with crisp black hands mounted neatly above board right pier
        clk_x = min(room_w / 2.0 - 320.0, cb_x + cb_w / 2.0 + 260.0)
        clk_z = min(wall_h - 320.0, cb_z + cb_h - 140.0)
        clk_rim = s3d.at(s3d.cylinder("cls_clock_rim", d=260.0, h=32.0), x=clk_x, y=by_face - 16.0, z=clk_z, rx=90)
        clk_face = s3d.at(s3d.cylinder("cls_clock_face", d=222.0, h=36.0), x=clk_x, y=by_face - 18.0, z=clk_z, rx=90)
        clk_hr = s3d.at(s3d.box("cls_clock_hr", 12.0, 8.0, 68.0), x=clk_x - 16.0, y=by_face - 38.0, z=clk_z + 18.0, ry=-32)
        clk_mn = s3d.at(s3d.box("cls_clock_mn", 9.0, 8.0, 92.0), x=clk_x + 22.0, y=by_face - 39.0, z=clk_z + 24.0, ry=48)
        s3d.material(clk_rim, "painted_metal", color="#262c34", roughness=0.35)
        s3d.material(clk_face, "ceramic", color="#f8f6f0", roughness=0.45)
        for p in (clk_hr, clk_mn):
            s3d.material(p, "painted_metal", color="#181b20", roughness=0.4)
        # Chair-rail horizontal oak trim across both walls (below chalkboard)
        rail_b = s3d.at(s3d.box("cls_rail_b", room_w, 26.0, 44.0), x=0.0, y=by_face - 13.0, z=840.0)
        rail_l = s3d.at(s3d.box("cls_rail_l", 26.0, room_d, 44.0), x=-room_w / 2.0 + 13.0, y=0.0, z=840.0)
        for p in (rail_b, rail_l):
            s3d.material(p, "oak", color=t_col, roughness=0.5)
        parts.extend([board_surface, f_top, f_bot, f_l, f_r, tray, eraser, chalk1, chalk2, *line_parts, clk_rim, clk_face, clk_hr, clk_mn, rail_b, rail_l])

    elif th == "garage":
        # Corrugated steel roller shutter door on Back Wall (+Y, right-center bay, ZERO residential windows!)
        by_face = room_d / 2.0
        lx_face = -room_w / 2.0
        door_w = min(2100.0, room_w * 0.48)
        door_h = min(1980.0, wall_h - 380.0)
        door_x = room_w * 0.20
        # Recessed backing plate + 14 corrugated horizontal steel slats
        backing = s3d.at(s3d.box("roller_backing", door_w, 24.0, door_h), x=door_x, y=by_face - 12.0, z=0.0)
        s3d.material(backing, "painted_metal", color="#69727d", roughness=0.48)
        parts.append(backing)
        n_slats = 14
        slat_h = door_h / n_slats
        for si in range(n_slats):
            sz = si * slat_h + 6.0
            slat = s3d.at(s3d.box(f"roller_slat_{si}", door_w - 30.0, 38.0, slat_h - 14.0), x=door_x, y=by_face - 22.0, z=sz)
            s3d.material(slat, "brushed_steel", color="#8d96a1" if si % 2 == 0 else "#818a95", roughness=0.42)
            parts.append(slat)
        # Dark steel vertical tracks + overhead roller drum hood + bottom rubber seal & lift handle
        trk_l = s3d.at(s3d.box("roller_trk_l", 68.0, 62.0, door_h + 120.0), x=door_x - door_w / 2.0 - 20.0, y=by_face - 31.0, z=0.0)
        trk_r = s3d.at(s3d.box("roller_trk_r", 68.0, 62.0, door_h + 120.0), x=door_x + door_w / 2.0 + 20.0, y=by_face - 31.0, z=0.0)
        hood = s3d.at(s3d.box("roller_hood", door_w + 140.0, 175.0, 210.0), x=door_x, y=by_face - 88.0, z=door_h)
        bot_bar = s3d.at(s3d.box("roller_bot", door_w, 48.0, 48.0), x=door_x, y=by_face - 28.0, z=0.0)
        handle = s3d.at(s3d.box("roller_handle", 180.0, 36.0, 28.0), x=door_x, y=by_face - 50.0, z=240.0)
        for p in (trk_l, trk_r, hood):
            s3d.material(p, "painted_metal", color="#3a4049", roughness=0.45)
        s3d.material(bot_bar, "rubber", color="#22262b", roughness=0.82)
        s3d.material(handle, "chrome", color="#cbd5e1", roughness=0.25)
        parts.extend([trk_l, trk_r, hood, bot_bar, handle])

        # Lower dark concrete dado band along Left Wall & Back Wall left section
        dado_l = s3d.at(s3d.box("garage_dado_l", 18.0, room_d, 860.0), x=lx_face + 9.0, y=0.0, z=0.0)
        dado_b = s3d.at(s3d.box("garage_dado_b", room_w - door_w - 220.0, 18.0, 860.0), x=-room_w / 2.0 + (room_w - door_w - 220.0) / 2.0, y=by_face - 9.0, z=0.0)
        for p in (dado_l, dado_b):
            s3d.material(p, "concrete", color="#8c949e", roughness=0.82)
        parts.extend([dado_l, dado_b])

        # Perforated tool pegboard mounted on Left Wall above workbench height (z=1060..1760mm)
        peg_y = room_d * 0.10
        peg_w = min(1320.0, room_d * 0.34)
        peg_frame = s3d.at(s3d.box("garage_peg_frame", 32.0, peg_w + 40.0, 680.0), x=lx_face + 16.0, y=peg_y, z=1080.0)
        peg_board = s3d.at(s3d.box("garage_peg_board", 22.0, peg_w, 640.0), x=lx_face + 24.0, y=peg_y, z=1100.0)
        s3d.material(peg_frame, "painted_metal", color="#2f353d", roughness=0.45)
        s3d.material(peg_board, "painted_metal", color="#47505c", roughness=0.52)
        parts.extend([peg_frame, peg_board])
        # Hanging wrenches, screwdriver & mallet silhouettes on pegboard
        for ti, (ty_off, th_t, tw_t, tc) in enumerate([
            (-420, 290, 32, "#cbd5e1"), (-320, 240, 28, "#cbd5e1"), (-220, 200, 24, "#cbd5e1"),
            (-60, 260, 34, "#dc2626"), (60, 260, 34, "#2563eb"), (220, 310, 44, "#d97706"), (380, 220, 56, "#dc2626"),
        ]):
            if abs(ty_off) < peg_w * 0.44:
                tool = s3d.at(s3d.box(f"peg_tool_{ti}", 18.0, tw_t, th_t), x=lx_face + 42.0, y=peg_y + ty_off, z=1320.0 - th_t * 0.35)
                s3d.material(tool, "brushed_steel" if tc == "#cbd5e1" else "painted_metal", color=tc, roughness=0.35)
                parts.append(tool)

        # Industrial overhead LED shop light bar along upper Left & Back fascia (illuminates workshop cleanly!)
        shop_housing_l = s3d.at(s3d.box("shop_light_hl", 120.0, room_d * 0.56, 54.0), x=lx_face + 95.0, y=0.0, z=wall_h - 140.0)
        shop_tube_l = s3d.at(s3d.box("shop_light_tl", 86.0, room_d * 0.52, 24.0), x=lx_face + 95.0, y=0.0, z=wall_h - 156.0)
        s3d.material(shop_housing_l, "painted_metal", color="#374151", roughness=0.4)
        s3d.material(shop_tube_l, "light", color="#f8fbff", emission=5.2)
        parts.extend([shop_housing_l, shop_tube_l])

    elif th == "library":
        # Warm paneled wood wainscoting (z=0..920mm) on both walls + tall Georgian mullioned windows on Left Wall
        by_face = room_d / 2.0
        lx_face = -room_w / 2.0
        wain_h = 880.0
        # Back wall wainscoting base panel + vertical recessed frames + chair rail
        wb_base = s3d.at(s3d.box("lib_wain_b", room_w, 22.0, wain_h), x=0.0, y=by_face - 11.0, z=0.0)
        wl_base = s3d.at(s3d.box("lib_wain_l", 22.0, room_d, wain_h), x=lx_face + 11.0, y=0.0, z=0.0)
        rail_b = s3d.at(s3d.box("lib_chair_rail_b", room_w, 42.0, 46.0), x=0.0, y=by_face - 21.0, z=wain_h)
        rail_l = s3d.at(s3d.box("lib_chair_rail_l", 42.0, room_d, 46.0), x=lx_face + 21.0, y=0.0, z=wain_h)
        for p in (wb_base, wl_base):
            s3d.material(p, "walnut", color="#8c5e38", roughness=0.48)
        for p in (rail_b, rail_l):
            s3d.material(p, "walnut", color="#6d4626", roughness=0.42)
        parts.extend([wb_base, wl_base, rail_b, rail_l])

        # Vertical raised wainscot panels for rich architectural rhythm
        n_pan_b = max(4, int(room_w // 700))
        pw_b = room_w / n_pan_b
        for i in range(n_pan_b):
            px = -room_w / 2.0 + (i + 0.5) * pw_b
            pan = s3d.at(s3d.box(f"lib_pan_b_{i}", pw_b - 130.0, 30.0, wain_h - 220.0), x=px, y=by_face - 15.0, z=120.0)
            s3d.material(pan, "oak", color="#7c5230", roughness=0.50)
            parts.append(pan)
        n_pan_l = max(4, int(room_d // 700))
        pw_l = room_d / n_pan_l
        for i in range(n_pan_l):
            py = -room_d / 2.0 + (i + 0.5) * pw_l
            pan = s3d.at(s3d.box(f"lib_pan_l_{i}", 30.0, pw_l - 130.0, wain_h - 220.0), x=lx_face + 15.0, y=py, z=120.0)
            s3d.material(pan, "oak", color="#7c5230", roughness=0.50)
            parts.append(pan)

        # Twin tall Georgian mullioned windows on Left Wall (above wainscot rail, z=960..2160mm)
        win_w = min(980.0, room_d * 0.25)
        win_h = min(1200.0, wall_h - 1140.0)
        left_wall = _add_window_on_left(
            left_wall, parts, wy=room_d * 0.22, win_w=win_w, win_h=win_h, win_z=960.0,
            room_w=room_w, wall_t=wall_t, trim_color="#6e4727", light_color=light_col,
            name_prefix="lib_win1", mullion_cols=2, mullion_rows=3, emission=2.8,
        )
        left_wall = _add_window_on_left(
            left_wall, parts, wy=-room_d * 0.22, win_w=win_w, win_h=win_h, win_z=960.0,
            room_w=room_w, wall_t=wall_t, trim_color="#6e4727", light_color=light_col,
            name_prefix="lib_win2", mullion_cols=2, mullion_rows=3, emission=2.8,
        )
        # Warm brass architectural sconce centered on Left Wall pier between the two tall windows
        sc_back = s3d.at(s3d.cylinder("lib_sconce_base", d=90.0, h=22.0), x=lx_face + 12.0, y=0.0, z=1620.0, ry=90)
        sc_arm = s3d.at(s3d.box("lib_sconce_arm", 95.0, 22.0, 22.0), x=lx_face + 52.0, y=0.0, z=1620.0)
        sc_globe = s3d.at(s3d.sphere("lib_sconce_bulb", d=120.0), x=lx_face + 92.0, y=0.0, z=1685.0)
        s3d.material(sc_back, "brass", color="#cfa349", roughness=0.28)
        s3d.material(sc_arm, "brass", color="#cfa349", roughness=0.28)
        s3d.material(sc_globe, "light", color="#ffe3a8", emission=4.5)
        parts.extend([sc_back, sc_arm, sc_globe])
        # Crown molding along wall tops
        cr_b = s3d.at(s3d.box("lib_crown_b", room_w, 55.0, 62.0), x=0.0, y=by_face - 28.0, z=wall_h - 62.0)
        cr_l = s3d.at(s3d.box("lib_crown_l", 55.0, room_d, 62.0), x=lx_face + 28.0, y=0.0, z=wall_h - 62.0)
        for p in (cr_b, cr_l):
            s3d.material(p, "walnut", color="#6d4626", roughness=0.45)
        parts.extend([cr_b, cr_l])

    elif th == "cafe":
        by_face = room_d / 2.0
        # Vertical oak wood-slat accent wall along Back Wall left half + hanging chalkboard menu board right half
        n_slats = 14
        slat_span = room_w * 0.42
        for i in range(n_slats):
            sx = -room_w * 0.44 + i * (slat_span / max(n_slats - 1, 1))
            sl = s3d.at(s3d.box(f"cafe_slat_{i}", 42.0, 32.0, wall_h - 140.0), x=sx, y=by_face - 16.0, z=95.0)
            s3d.material(sl, "oak", color="#9f6d40", roughness=0.48)
            parts.append(sl)
        # Menu chalkboard on Back Wall right half
        mb_w, mb_h, mb_x = 1280.0, 740.0, room_w * 0.22
        mb = s3d.at(s3d.box("cafe_menu", mb_w, 26.0, mb_h), x=mb_x, y=by_face - 14.0, z=1240.0)
        mbf = s3d.at(s3d.box("cafe_menu_f", mb_w + 56.0, 20.0, mb_h + 56.0), x=mb_x, y=by_face - 10.0, z=1212.0)
        s3d.material(mb, "concrete", color="#22262b", roughness=0.78)
        s3d.material(mbf, "walnut", color="#6b4423", roughness=0.48)
        parts.extend([mb, mbf])
        left_wall = _add_window_on_left(
            left_wall, parts, wy=-room_d * 0.04, win_w=min(1450.0, room_d * 0.38), win_h=1120.0, win_z=860.0,
            room_w=room_w, wall_t=wall_t, trim_color="#4b3525", light_color=light_col,
            name_prefix="cafe_win", mullion_cols=3, mullion_rows=2, emission=2.8,
        )

    elif th == "studio":
        by_face = room_d / 2.0
        lx_face = -room_w / 2.0
        # Acoustic foam/wood diffuser slats on both walls
        for i in range(10):
            sx = -room_w * 0.36 + i * (room_w * 0.72 / 9.0)
            sl = s3d.at(s3d.box(f"studio_slat_b_{i}", 52.0, 34.0, wall_h * 0.52), x=sx, y=by_face - 18.0, z=wall_h * 0.36)
            s3d.material(sl, "walnut", color="#6e4d34" if i % 2 == 0 else "#363e4d", roughness=0.6)
            parts.append(sl)
        for i in range(8):
            sy = -room_d * 0.32 + i * (room_d * 0.64 / 7.0)
            sl = s3d.at(s3d.box(f"studio_slat_l_{i}", 34.0, 52.0, wall_h * 0.52), x=lx_face + 18.0, y=sy, z=wall_h * 0.36)
            s3d.material(sl, "walnut", color="#363e4d" if i % 2 == 0 else "#6e4d34", roughness=0.6)
            parts.append(sl)

    else:
        # `bedroom` / `default`: respect `window_wall` cleanly
        win_w, win_h, win_z = min(1150.0, room_w * 0.34), 1050.0, 820.0
        if window_wall in ("back", "both"):
            back_wall = _add_window_on_back(
                back_wall, parts, wx=room_w * 0.18, win_w=win_w, win_h=win_h, win_z=win_z,
                room_d=room_d, wall_t=wall_t, trim_color=t_col, light_color=light_col,
                name_prefix="win_b", mullion_cols=2, mullion_rows=2,
            )
        if window_wall in ("left", "both"):
            left_wall = _add_window_on_left(
                left_wall, parts, wy=-room_d * 0.08, win_w=win_w, win_h=win_h, win_z=win_z,
                room_w=room_w, wall_t=wall_t, trim_color=t_col, light_color=light_col,
                name_prefix="win_l", mullion_cols=2, mullion_rows=2,
            )
        # Optional wall art ONLY for bedroom (or if explicitly requested via wall_art=True)
        show_art = THEME_PRESETS[th].get("wall_art", False) if wall_art is None else bool(wall_art)
        if show_art:
            art1 = s3d.at(s3d.box("wall_art_frame_1", 460.0, 28.0, 560.0), x=-room_w * 0.24, y=room_d / 2.0 - 14.0, z=1320.0)
            art1_in = s3d.at(s3d.box("wall_art_canvas_1", 390.0, 32.0, 490.0), x=-room_w * 0.24, y=room_d / 2.0 - 18.0, z=1355.0)
            s3d.material(art1, "walnut", color="#5a3c24", roughness=0.5)
            s3d.material(art1_in, "fabric", color="#e6b88a" if not neon_strip else _hex(neon_color, "#7c3aed"), roughness=0.7)
            parts.extend([art1, art1_in])

    s3d.material(back_wall, "concrete", color=w_col, roughness=0.84)
    s3d.material(left_wall, "concrete", color=w_col, roughness=0.84)
    parts.extend([back_wall, left_wall])

    # 4. Baseboard trim & top wall cap (protrude cleanly proud of wainscoting to prevent coplanar z-fighting!)
    if th != "garage":
        bb_thick = 36.0 if th == "library" else 22.0
        bb_back = s3d.at(s3d.box("baseboard_back", room_w, bb_thick, 95.0), x=0.0, y=room_d / 2.0 - bb_thick / 2.0, z=0.0)
        bb_left = s3d.at(s3d.box("baseboard_left", bb_thick, room_d, 95.0), x=-room_w / 2.0 + bb_thick / 2.0, y=0.0, z=0.0)
        for p in (bb_back, bb_left):
            s3d.material(p, "walnut" if th == "library" else "oak", color="#6d4626" if th == "library" else t_col, roughness=0.48)
        parts.extend([bb_back, bb_left])

    cap_back = s3d.at(s3d.box("cap_back", total_w + 16.0, wall_t + 16.0, 28.0), x=cx, y=room_d / 2.0 + wall_t / 2.0, z=wall_h)
    cap_left = s3d.at(s3d.box("cap_left", wall_t + 16.0, room_d + 16.0, 28.0), x=-room_w / 2.0 - wall_t / 2.0, y=0.0, z=wall_h)
    cap_mat = "concrete" if th == "garage" else "oak"
    for p in (cap_back, cap_left):
        s3d.material(p, cap_mat, color=t_col, roughness=0.58)
    parts.extend([cap_back, cap_left])

    # 5. Optional Neon LED Strip (strictly for studio/gamer mood, never classroom/library/garage)
    if neon_strip and th not in ("classroom", "garage", "library"):
        nc = _hex(neon_color, "#8b5cf6")
        strip_b = s3d.at(s3d.box("neon_back", room_w - 260.0, 22.0, 26.0), x=0.0, y=room_d / 2.0 - 14.0, z=wall_h - 140.0)
        strip_l = s3d.at(s3d.box("neon_left", 22.0, room_d - 260.0, 26.0), x=-room_w / 2.0 + 14.0, y=0.0, z=wall_h - 140.0)
        s3d.material(strip_b, "light", color=nc, emission=6.5)
        s3d.material(strip_l, "light", color="#38bdf8", emission=6.5)
        parts.extend([strip_b, strip_l])

    return s3d.assembly(f"room_shell_{th}", *parts)


# ---------------------------------------------------------------------------
# 32 Canonical High-Craft Parametric Furniture & Tabletop Modules (Front = -Y, Bottom Z = 0)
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

    # ---- ORIGINAL 14 MODULES ----
    if kind == "bed":
        wood_c = _hex(accent_color, "#9f7247")
        bedding_c = _hex(color, "#d9cbb8")
        leg_h, frame_h, matt_h = 130.0, 200.0, 220.0
        frame = s3d.at(s3d.box(f"{name}_frame", W, D, frame_h), z=leg_h)
        s3d.material(frame, _mat(material, "oak"), color=wood_c, roughness=0.5)
        hb = s3d.at(s3d.fillet(s3d.box(f"{name}_headboard", W, 68.0, H - leg_h), r=8.0), y=D / 2.0 - 34.0, z=leg_h)
        s3d.material(hb, _mat(material, "oak"), color=wood_c, roughness=0.48)
        matt = s3d.at(s3d.fillet(s3d.box(f"{name}_mattress", W - 70.0, D - 110.0, matt_h), r=18.0), y=-25.0, z=leg_h + frame_h - 35.0)
        s3d.material(matt, "fabric", color="#f5f2ec", roughness=0.88)
        duvet = s3d.at(s3d.fillet(s3d.box(f"{name}_duvet", W - 45.0, D * 0.62, matt_h + 26.0), r=24.0), y=-D * 0.16, z=leg_h + frame_h - 40.0)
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
        lx, ly = -W / 2.0 + 65.0, D / 2.0 - 50.0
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
        wood_c = _hex(color, "#8a5c34")
        bt = 26.0
        sl = s3d.at(s3d.box(f"{name}_sl", bt, D, H), x=-W / 2.0 + bt / 2.0, z=0.0)
        sr = s3d.at(s3d.box(f"{name}_sr", bt, D, H), x=W / 2.0 - bt / 2.0, z=0.0)
        bk = s3d.at(s3d.box(f"{name}_bk", W - 2 * bt, 14.0, H - 65.0), y=D / 2.0 - 10.0, z=65.0)
        pl = s3d.at(s3d.box(f"{name}_pl", W - 2 * bt, D - 24.0, 72.0), y=8.0, z=0.0)
        crown = s3d.at(s3d.box(f"{name}_cr", W + 24.0, D + 18.0, 32.0), y=-6.0, z=H)
        for p in (sl, sr, pl, crown):
            s3d.material(p, _mat(material, "oak"), color=wood_c, roughness=0.46)
        s3d.material(bk, "birch", color="#cfa97e", roughness=0.58)
        shelves = []
        books = []
        book_palette = ["#b3463d", "#2d6a62", "#c88d32", "#395580", "#764974", "#c96f43", "#4c6b42", "#8b3a3a"]
        n_tiers = 5
        uh = H - 72.0 - bt
        for i in range(n_tiers + 1):
            sz = 72.0 + i * (uh / n_tiers)
            sh = s3d.at(s3d.box(f"{name}_sh{i}", W - 2 * bt, D - 16.0, bt), y=-4.0, z=sz)
            s3d.material(sh, "oak", color=wood_c, roughness=0.48)
            shelves.append(sh)
            if i < n_tiers:
                n_b = max(6, int((W - 2 * bt) // 95))
                span = W - 2 * bt - 90.0
                for b in range(n_b):
                    bx = -span / 2.0 + b * (span / max(n_b - 1, 1))
                    bw = 36.0 + ((i + b) % 3) * 10.0
                    bh = min((uh / n_tiers) - bt - 34.0, 175.0 + ((i * 5 + b * 3) % 4) * 26.0)
                    bk_ob = s3d.at(s3d.box(f"{name}_bk_{i}_{b}", bw, D * 0.64, bh), x=bx, y=-14.0, z=sz + bt)
                    s3d.material(bk_ob, "fabric", color=book_palette[(i * 3 + b) % len(book_palette)], roughness=0.72)
                    books.append(bk_ob)
        return s3d.assembly(name, sl, sr, bk, pl, crown, *shelves, *books)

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
        pot_c = _hex(accent_color, "#c77452")
        leaf_c = _hex(color, "#3f824d")
        pot = s3d.cone(f"{name}_pot", d=W * 0.58, h=260.0, d2=W * 0.80)
        soil = s3d.at(s3d.cylinder(f"{name}_soil", d=W * 0.72, h=25.0), z=235.0)
        s3d.material(pot, "ceramic", color=pot_c, roughness=0.45)
        s3d.material(soil, "walnut", color="#4a3728", roughness=0.9)
        leaves = []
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
        rug_c = _hex(color, "#d8c3a5")
        border_c = _hex(accent_color, "#9e7b56")
        base = s3d.at(s3d.fillet(s3d.box(f"{name}_rug", W, D, 12.0), r=4.0), z=1.0)
        inner = s3d.at(s3d.box(f"{name}_rug_in", W - 160.0, D - 160.0, 14.0), z=1.0)
        s3d.material(base, "fabric", color=border_c, roughness=0.95)
        s3d.material(inner, "fabric", color=rug_c, roughness=0.95)
        return s3d.assembly(name, base, inner)

    if kind == "round_rug":
        rug_c = _hex(color, "#e3d4be")
        rd = min(W, D)
        ob = s3d.at(s3d.cylinder(f"{name}_rrug", d=rd, h=14.0), z=1.0)
        s3d.material(ob, "fabric", color=rug_c, roughness=0.95)
        return s3d.assembly(name, ob)

    # ---- E20 V2 NEW CANONICAL FURNITURE MODULES ----
    if kind == "teacher_desk":
        wood_c = _hex(color, "#9b6b3e")
        acc_c = _hex(accent_color, "#593b21")
        top_t = 36.0
        leg_h = H - top_t
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, top_t), r=4.0), z=leg_h)
        s3d.material(top, _mat(material, "oak"), color=wood_c, roughness=0.40)
        # Modesty panel along FRONT (-Y) facing students!
        modesty = s3d.at(s3d.box(f"{name}_mod", W - 110.0, 26.0, leg_h * 0.72), y=-D / 2.0 + 48.0, z=leg_h * 0.24)
        s3d.material(modesty, "oak", color=acc_c, roughness=0.48)
        # Right 3-drawer pedestal (accessible from +Y teacher side)
        ped_w = min(400.0, W * 0.30)
        ped_x = W / 2.0 - ped_w / 2.0 - 38.0
        ped = s3d.at(s3d.box(f"{name}_ped", ped_w, D - 70.0, leg_h - 45.0), x=ped_x, z=45.0)
        s3d.material(ped, "oak", color=wood_c, roughness=0.46)
        handles = []
        for di in range(3):
            dz = 155.0 + di * 200.0
            hd = s3d.at(s3d.box(f"{name}_dh{di}", 110.0, 18.0, 16.0), x=ped_x, y=D / 2.0 - 30.0, z=dz)
            s3d.material(hd, "brass", color="#cfa64c", roughness=0.28)
            handles.append(hd)
        # Left side panel + 4 solid square legs
        lside = s3d.at(s3d.box(f"{name}_lside", 36.0, D - 70.0, leg_h - 45.0), x=-W / 2.0 + 56.0, z=45.0)
        s3d.material(lside, "oak", color=wood_c, roughness=0.46)
        legs = [
            s3d.at(s3d.box(f"{name}_leg{i}", 48.0, 48.0, leg_h), x=sx * (W / 2.0 - 52.0), y=sy * (D / 2.0 - 52.0), z=0.0)
            for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1)
        ]
        for lg in legs:
            s3d.material(lg, "walnut", color=acc_c, roughness=0.52)
        return s3d.assembly(name, top, modesty, ped, lside, *handles, *legs)

    if kind == "student_desk":
        top_c = _hex(color, "#d7b483")
        frame_c = _hex(accent_color, "#45505e")
        top_t = 26.0
        leg_h = H - top_t
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, top_t), r=3.0), z=leg_h)
        s3d.material(top, _mat(material, "birch"), color=top_c, roughness=0.42)
        # Open under-desk book cubby
        cubby_bot = s3d.at(s3d.box(f"{name}_cbot", W - 80.0, D - 90.0, 18.0), z=leg_h - 135.0)
        cubby_front = s3d.at(s3d.box(f"{name}_cf", W - 80.0, 16.0, 125.0), y=-D / 2.0 + 52.0, z=leg_h - 130.0)
        cubby_l = s3d.at(s3d.box(f"{name}_cl", 16.0, D - 90.0, 125.0), x=-W / 2.0 + 48.0, z=leg_h - 130.0)
        cubby_r = s3d.at(s3d.box(f"{name}_cr", 16.0, D - 90.0, 125.0), x=W / 2.0 - 48.0, z=leg_h - 130.0)
        for p in (cubby_bot, cubby_front, cubby_l, cubby_r):
            s3d.material(p, "painted_metal", color="#64748b", roughness=0.42)
        # Tubular steel legs + crossbars
        lx, ly = W / 2.0 - 40.0, D / 2.0 - 42.0
        legs = []
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            lg = s3d.at(s3d.cylinder(f"{name}_lg{i}", d=28.0, h=leg_h), x=sx * lx, y=sy * ly, z=0.0)
            s3d.material(lg, "painted_metal", color=frame_c, roughness=0.38)
            legs.append(lg)
        bar_l = s3d.at(s3d.box(f"{name}_bl", 24.0, D - 84.0, 22.0), x=-lx, z=120.0)
        bar_r = s3d.at(s3d.box(f"{name}_br", 24.0, D - 84.0, 22.0), x=lx, z=120.0)
        for p in (bar_l, bar_r):
            s3d.material(p, "painted_metal", color=frame_c, roughness=0.38)
        return s3d.assembly(name, top, cubby_bot, cubby_front, cubby_l, cubby_r, *legs, bar_l, bar_r)

    if kind == "student_chair":
        wood_c = _hex(color, "#cfa572")
        frame_c = _hex(accent_color, "#45505e")
        seat_h = 430.0
        seat = s3d.at(s3d.fillet(s3d.box(f"{name}_seat", W - 30.0, D - 40.0, 26.0), r=6.0), y=-10.0, z=seat_h - 26.0)
        back = s3d.at(s3d.fillet(s3d.box(f"{name}_back", W - 40.0, 24.0, 210.0), r=6.0), y=D / 2.0 - 30.0, z=H - 220.0)
        for p in (seat, back):
            s3d.material(p, _mat(material, "birch"), color=wood_c, roughness=0.44)
        lx, ly = W / 2.0 - 34.0, D / 2.0 - 36.0
        fl = s3d.at(s3d.cylinder(f"{name}_fl", d=22.0, h=seat_h - 22.0), x=-lx, y=-ly, z=0.0)
        fr = s3d.at(s3d.cylinder(f"{name}_fr", d=22.0, h=seat_h - 22.0), x=lx, y=-ly, z=0.0)
        bl = s3d.at(s3d.cylinder(f"{name}_bl", d=22.0, h=H - 60.0), x=-lx, y=ly, z=0.0)
        br = s3d.at(s3d.cylinder(f"{name}_br", d=22.0, h=H - 60.0), x=lx, y=ly, z=0.0)
        cross = s3d.at(s3d.box(f"{name}_cr", W - 68.0, 20.0, 20.0), y=0.0, z=seat_h - 46.0)
        for p in (fl, fr, bl, br, cross):
            s3d.material(p, "painted_metal", color=frame_c, roughness=0.38)
        return s3d.assembly(name, seat, back, fl, fr, bl, br, cross)

    if kind in ("whiteboard", "chalkboard"):
        is_wb = kind == "whiteboard"
        board_h = min(980.0, H * 0.56)
        board_z = H - board_h - 40.0
        surf = s3d.at(s3d.box(f"{name}_surf", W - 80.0, 26.0, board_h), z=board_z)
        s3d.material(surf, "glossy_plastic" if is_wb else "concrete", color="#f5f7fa" if is_wb else "#214635", roughness=0.18 if is_wb else 0.78)
        frame_c = _hex(accent_color, "#b8c0ca" if is_wb else "#8f6239")
        ft = 36.0
        f_top = s3d.at(s3d.box(f"{name}_ft", W, 38.0, ft), z=board_z + board_h)
        f_bot = s3d.at(s3d.box(f"{name}_fb", W, 38.0, ft), z=board_z - ft)
        f_l = s3d.at(s3d.box(f"{name}_fl", ft, 38.0, board_h + 2 * ft), x=-W / 2.0 + ft / 2.0, z=board_z - ft)
        f_r = s3d.at(s3d.box(f"{name}_fr", ft, 38.0, board_h + 2 * ft), x=W / 2.0 - ft / 2.0, z=board_z - ft)
        tray = s3d.at(s3d.box(f"{name}_tray", W * 0.80, 68.0, 20.0), y=-40.0, z=board_z - ft - 6.0)
        # Rolling H-stand legs
        post_l = s3d.at(s3d.box(f"{name}_pl", 36.0, 36.0, board_z + board_h * 0.5), x=-W / 2.0 + 18.0, z=30.0)
        post_r = s3d.at(s3d.box(f"{name}_pr", 36.0, 36.0, board_z + board_h * 0.5), x=W / 2.0 - 18.0, z=30.0)
        foot_l = s3d.at(s3d.box(f"{name}_ftl", 42.0, D, 34.0), x=-W / 2.0 + 18.0, z=12.0)
        foot_r = s3d.at(s3d.box(f"{name}_ftr", 42.0, D, 34.0), x=W / 2.0 - 18.0, z=12.0)
        bar_b = s3d.at(s3d.box(f"{name}_bb", W - 36.0, 34.0, 34.0), z=260.0)
        f_mat_name = "aluminium" if is_wb else "oak"
        for p in (f_top, f_bot, f_l, f_r, tray):
            s3d.material(p, f_mat_name, color=frame_c, roughness=0.35)
        for p in (post_l, post_r, foot_l, foot_r, bar_b):
            s3d.material(p, "painted_metal", color="#3a424d", roughness=0.4)
        return s3d.assembly(name, surf, f_top, f_bot, f_l, f_r, tray, post_l, post_r, foot_l, foot_r, bar_b)

    if kind == "workbench":
        top_c = _hex(color, "#b6834c")
        frame_c = _hex(accent_color, "#343b45")
        top_t = 54.0
        leg_h = H - top_t
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, top_t), r=4.0), z=leg_h)
        s3d.material(top, _mat(material, "oak"), color=top_c, roughness=0.46)
        # Back lip & under-shelf
        lip = s3d.at(s3d.box(f"{name}_lip", W, 26.0, 62.0), y=D / 2.0 - 13.0, z=H)
        s3d.material(lip, "oak", color="#8c5f32", roughness=0.5)
        shelf = s3d.at(s3d.box(f"{name}_shelf", W - 120.0, D - 100.0, 26.0), z=210.0)
        s3d.material(shelf, "birch", color="#a37a4e", roughness=0.58)
        # 4 heavy square steel legs + front apron + bench vise on front-left corner!
        lx, ly = W / 2.0 - 52.0, D / 2.0 - 52.0
        steel_parts = []
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            steel_parts.append(s3d.at(s3d.box(f"{name}_lg{i}", 52.0, 52.0, leg_h), x=sx * lx, y=sy * ly, z=0.0))
        steel_parts.append(s3d.at(s3d.box(f"{name}_apron_f", W - 104.0, 32.0, 68.0), y=-ly, z=leg_h - 68.0))
        steel_parts.append(s3d.at(s3d.box(f"{name}_apron_b", W - 104.0, 32.0, 68.0), y=ly, z=leg_h - 68.0))
        for p in steel_parts:
            s3d.material(p, "painted_metal", color=frame_c, roughness=0.42)
        # Cast-iron bench vise mounted cleanly on front-left corner edge of workbench
        vise_base = s3d.at(s3d.box(f"{name}_vise_b", 125.0, 120.0, 72.0), x=-W / 2.0 + 105.0, y=-D / 2.0 + 62.0, z=H)
        vise_jaw = s3d.at(s3d.box(f"{name}_vise_j", 122.0, 42.0, 90.0), x=-W / 2.0 + 105.0, y=-D / 2.0 + 10.0, z=H)
        vise_bar = s3d.at(s3d.cylinder(f"{name}_vise_h", d=16.0, h=130.0), x=-W / 2.0 + 40.0, y=-D / 2.0 - 26.0, z=H + 34.0, ry=90)
        s3d.material(vise_base, "painted_metal", color="#235789", roughness=0.45)
        s3d.material(vise_jaw, "painted_metal", color="#1e4973", roughness=0.45)
        s3d.material(vise_bar, "chrome", color="#d1d5db", roughness=0.25)
        return s3d.assembly(name, top, lip, shelf, *steel_parts, vise_base, vise_jaw, vise_bar)

    if kind == "tool_cabinet":
        body_c = _hex(color, "#c82828")
        acc_c = _hex(accent_color, "#1f242b")
        wheel_h = 85.0
        body_h = H - wheel_h - 22.0
        body = s3d.at(s3d.box(f"{name}_body", W, D, body_h), z=wheel_h)
        s3d.material(body, _mat(material, "painted_metal"), color=body_c, roughness=0.32)
        mat_top = s3d.at(s3d.box(f"{name}_mat", W - 26.0, D - 26.0, 22.0), z=wheel_h + body_h)
        s3d.material(mat_top, "rubber", color=acc_c, roughness=0.82)
        # 5 beveled front drawers + brushed aluminum pull strips (FRONT = -Y!)
        drawers = []
        n_dr = 5
        dh = (body_h - 90.0) / n_dr
        for i in range(n_dr):
            dz = wheel_h + 38.0 + i * dh
            dr = s3d.at(s3d.box(f"{name}_dr{i}", W - 76.0, 24.0, dh - 18.0), y=-D / 2.0 - 10.0, z=dz)
            pull = s3d.at(s3d.box(f"{name}_pl{i}", W - 120.0, 28.0, 22.0), y=-D / 2.0 - 20.0, z=dz + dh - 44.0)
            s3d.material(dr, "painted_metal", color="#b42020", roughness=0.35)
            s3d.material(pull, "aluminium", color="#d8dee6", roughness=0.25)
            drawers.extend([dr, pull])
        # Side chrome push handle
        push_bar = s3d.at(s3d.cylinder(f"{name}_push", d=26.0, h=D * 0.68), x=W / 2.0 + 48.0, z=H - 110.0, rx=90)
        s3d.material(push_bar, "chrome", color="#d8dee6", roughness=0.22)
        # 4 heavy caster wheels
        wheels = []
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            wh = s3d.at(s3d.cylinder(f"{name}_wh{i}", d=wheel_h, h=38.0), x=sx * (W / 2.0 - 80.0), y=sy * (D / 2.0 - 75.0), z=wheel_h / 2.0, ry=90)
            s3d.material(wh, "rubber", color="#181b20", roughness=0.85)
            wheels.append(wh)
        return s3d.assembly(name, body, mat_top, *drawers, push_bar, *wheels)

    if kind == "library_bookshelf":
        # FREESTANDING DOUBLE-SIDED OAK LIBRARY AISLE BOOKCASE (books visible on BOTH -Y and +Y faces!)
        wood_c = _hex(color, "#875a33")
        trim_c = _hex(accent_color, "#664121")
        bt = 30.0
        plinth = s3d.at(s3d.box(f"{name}_pl", W - 16.0, D - 16.0, 78.0), z=0.0)
        sl = s3d.at(s3d.box(f"{name}_sl", bt, D, H - 28.0), x=-W / 2.0 + bt / 2.0, z=0.0)
        sr = s3d.at(s3d.box(f"{name}_sr", bt, D, H - 28.0), x=W / 2.0 - bt / 2.0, z=0.0)
        center_div = s3d.at(s3d.box(f"{name}_div", W - 2 * bt, 18.0, H - 106.0), z=78.0)
        top_cap = s3d.at(s3d.box(f"{name}_cap", W + 34.0, D + 34.0, 36.0), z=H - 36.0)
        for p in (sl, sr, plinth):
            s3d.material(p, _mat(material, "oak"), color=wood_c, roughness=0.46)
        for p in (center_div, top_cap):
            s3d.material(p, "walnut", color=trim_c, roughness=0.44)
        shelves = []
        books = []
        palette = ["#a83b32", "#265c55", "#c98c2e", "#365078", "#6d426c", "#be6238", "#3e5e38", "#7d2e36", "#4c6a82"]
        n_tiers = 4
        uh = H - 78.0 - 36.0 - bt
        for i in range(n_tiers):
            sz = 78.0 + i * (uh / n_tiers)
            sh = s3d.at(s3d.box(f"{name}_sh{i}", W - 2 * bt, D - 18.0, bt), z=sz)
            s3d.material(sh, "oak", color=wood_c, roughness=0.48)
            shelves.append(sh)
            # Pack colorful books neatly on BOTH front (-Y) and back (+Y) shelf faces!
            n_b = max(7, int((W - 2 * bt) // 105))
            span = W - 2 * bt - 88.0
            for side_idx, sy_dir in enumerate((-1.0, 1.0)):
                for b in range(n_b):
                    bx = -span / 2.0 + b * (span / max(n_b - 1, 1))
                    bw = 38.0 + ((i + b + side_idx) % 3) * 12.0
                    bh = min((uh / n_tiers) - bt - 34.0, 175.0 + ((i * 5 + b * 3 + side_idx * 2) % 4) * 28.0)
                    bk = s3d.at(
                        s3d.box(f"{name}_bk_{i}_{side_idx}_{b}", bw, D * 0.36, bh),
                        x=bx,
                        y=sy_dir * (D * 0.24),
                        z=sz + bt,
                    )
                    s3d.material(bk, "fabric", color=palette[(i * 4 + b + side_idx * 3) % len(palette)], roughness=0.72)
                    books.append(bk)
        return s3d.assembly(name, plinth, sl, sr, center_div, top_cap, *shelves, *books)

    if kind == "reading_table":
        top_c = _hex(color, "#7a4f2d")
        leg_c = _hex(accent_color, "#54351c")
        top_t = 38.0
        leg_h = H - top_t
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W, D, top_t), r=5.0), z=leg_h)
        s3d.material(top, _mat(material, "walnut"), color=top_c, roughness=0.40)
        apron_f = s3d.at(s3d.box(f"{name}_af", W - 140.0, 26.0, 72.0), y=-D / 2.0 + 78.0, z=leg_h - 72.0)
        apron_b = s3d.at(s3d.box(f"{name}_ab", W - 140.0, 26.0, 72.0), y=D / 2.0 - 78.0, z=leg_h - 72.0)
        apron_l = s3d.at(s3d.box(f"{name}_al", 26.0, D - 160.0, 72.0), x=-W / 2.0 + 78.0, z=leg_h - 72.0)
        apron_r = s3d.at(s3d.box(f"{name}_ar", 26.0, D - 160.0, 72.0), x=W / 2.0 - 78.0, z=leg_h - 72.0)
        stretcher = s3d.at(s3d.box(f"{name}_str", W - 170.0, 38.0, 32.0), z=190.0)
        for p in (apron_f, apron_b, apron_l, apron_r, stretcher):
            s3d.material(p, "walnut", color=leg_c, roughness=0.48)
        legs = []
        lx, ly = W / 2.0 - 78.0, D / 2.0 - 78.0
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
            lg = s3d.at(s3d.box(f"{name}_lg{i}", 54.0, 54.0, leg_h), x=sx * lx, y=sy * ly, z=0.0)
            s3d.material(lg, "walnut", color=leg_c, roughness=0.48)
            legs.append(lg)
        return s3d.assembly(name, top, apron_f, apron_b, apron_l, apron_r, stretcher, *legs)

    if kind == "study_chair":
        wood_c = _hex(accent_color, "#7a4e2b")
        seat_c = _hex(color, "#2d5a46")
        seat_h = 445.0
        back_h = max(360.0, H - seat_h)
        seat_base = s3d.at(s3d.box(f"{name}_sbase", W - 16.0, D - 16.0, 32.0), z=seat_h - 48.0)
        seat_pad = s3d.at(s3d.fillet(s3d.box(f"{name}_spad", W - 32.0, D - 44.0, 34.0), r=10.0), y=-8.0, z=seat_h - 24.0)
        s3d.material(seat_base, "walnut", color=wood_c, roughness=0.46)
        s3d.material(seat_pad, "leather", color=seat_c, roughness=0.52)
        lx, ly = W / 2.0 - 28.0, D / 2.0 - 28.0
        parts = [
            s3d.at(s3d.box(f"{name}_fl", 34.0, 34.0, seat_h - 40.0), x=-lx, y=-ly, z=0.0),
            s3d.at(s3d.box(f"{name}_fr", 34.0, 34.0, seat_h - 40.0), x=lx, y=-ly, z=0.0),
            s3d.at(s3d.box(f"{name}_bl", 34.0, 34.0, H), x=-lx, y=ly, z=0.0),
            s3d.at(s3d.box(f"{name}_br", 34.0, 34.0, H), x=lx, y=ly, z=0.0),
            s3d.at(s3d.box(f"{name}_topr", W - 12.0, 28.0, 78.0), y=ly, z=H - 86.0),
            s3d.at(s3d.box(f"{name}_slat1", 34.0, 18.0, back_h - 100.0), x=-W * 0.16, y=ly, z=seat_h + 10.0),
            s3d.at(s3d.box(f"{name}_slat2", 34.0, 18.0, back_h - 100.0), x=W * 0.16, y=ly, z=seat_h + 10.0),
        ]
        for p in parts:
            s3d.material(p, "walnut", color=wood_c, roughness=0.46)
        return s3d.assembly(name, seat_base, seat_pad, *parts)

    if kind == "shelving_rack":
        frame_c = _hex(accent_color, "#343b44")
        deck_c = _hex(color, "#a88760")
        lx, ly = W / 2.0 - 22.0, D / 2.0 - 22.0
        posts = [
            s3d.at(s3d.box(f"{name}_p{i}", 38.0, 38.0, H), x=sx * lx, y=sy * ly, z=0.0)
            for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1)
        ]
        for p in posts:
            s3d.material(p, "painted_metal", color=frame_c, roughness=0.45)
        decks = []
        cargo = []
        n_sh = 4
        for si in range(n_sh):
            sz = 120.0 + si * ((H - 220.0) / (n_sh - 1))
            dk = s3d.at(s3d.box(f"{name}_dk{si}", W - 26.0, D - 26.0, 24.0), z=sz)
            s3d.material(dk, "birch", color=deck_c, roughness=0.62)
            decks.append(dk)
            # Populate shelves with realistic garage bins, oil jugs & paint cans!
            if si == 0:
                bin1 = s3d.at(s3d.box(f"{name}_b1", 360.0, D * 0.72, 230.0), x=-W * 0.24, z=sz + 24.0)
                bin2 = s3d.at(s3d.box(f"{name}_b2", 360.0, D * 0.72, 230.0), x=W * 0.22, z=sz + 24.0)
                s3d.material(bin1, "plastic", color="#2563eb", roughness=0.45)
                s3d.material(bin2, "plastic", color="#dc2626", roughness=0.45)
                cargo.extend([bin1, bin2])
            elif si == 1:
                for ci, (cx_o, cc) in enumerate([(-320, "#eab308"), (-160, "#22c55e"), (40, "#ea580c"), (240, "#475569")]):
                    if abs(cx_o) < W * 0.42:
                        can = s3d.at(s3d.cylinder(f"{name}_can{ci}", d=120.0, h=190.0), x=cx_o, z=sz + 24.0)
                        s3d.material(can, "painted_metal", color=cc, roughness=0.35)
                        cargo.append(can)
            elif si == 2:
                crate = s3d.at(s3d.box(f"{name}_cr1", 400.0, D * 0.72, 210.0), x=-W * 0.20, z=sz + 24.0)
                jug1 = s3d.at(s3d.box(f"{name}_jg1", 120.0, 180.0, 240.0), x=W * 0.16, z=sz + 24.0)
                jug2 = s3d.at(s3d.box(f"{name}_jg2", 120.0, 180.0, 240.0), x=W * 0.32, z=sz + 24.0)
                s3d.material(crate, "plastic", color="#334155", roughness=0.5)
                s3d.material(jug1, "plastic", color="#f59e0b", roughness=0.4)
                s3d.material(jug2, "plastic", color="#16a34a", roughness=0.4)
                cargo.extend([crate, jug1, jug2])
        return s3d.assembly(name, *posts, *decks, *cargo)

    if kind == "oil_barrel":
        drum_c = _hex(color, "#d99b1e")
        diam = min(W, D)
        body = s3d.cylinder(f"{name}_body", d=diam * 0.94, h=H)
        s3d.material(body, _mat(material, "painted_metal"), color=drum_c, roughness=0.42)
        ribs = []
        for idx, rz_frac in enumerate((0.02, 0.34, 0.66, 0.97)):
            rb = s3d.at(s3d.cylinder(f"{name}_rib{idx}", d=diam, h=28.0), z=H * rz_frac)
            s3d.material(rb, "painted_metal", color="#b88016", roughness=0.45)
            ribs.append(rb)
        bung1 = s3d.at(s3d.cylinder(f"{name}_bung1", d=58.0, h=24.0), x=diam * 0.22, z=H)
        bung2 = s3d.at(s3d.cylinder(f"{name}_bung2", d=38.0, h=24.0), x=-diam * 0.22, z=H)
        for p in (bung1, bung2):
            s3d.material(p, "brushed_steel", color="#94a3b8", roughness=0.35)
        return s3d.assembly(name, body, *ribs, bung1, bung2)

    if kind == "air_compressor":
        tank_c = _hex(color, "#207a8c")
        tank_d = min(D * 0.72, 270.0)
        tank_len = W * 0.74
        wheel_d = 170.0
        tank_cz = wheel_d * 0.55 + tank_d * 0.5
        # Cylinder extends along +Z before ry=90 -> shifts along +X, so offset by -tank_len/2 to center strictly at X=0!
        tank = s3d.at(s3d.cylinder(f"{name}_tank", d=tank_d, h=tank_len), x=-tank_len / 2.0, z=tank_cz, ry=90)
        cap_l = s3d.at(s3d.sphere(f"{name}_capl", d=tank_d * 0.99), x=-tank_len / 2.0, z=tank_cz)
        cap_r = s3d.at(s3d.sphere(f"{name}_capr", d=tank_d * 0.99), x=tank_len / 2.0, z=tank_cz)
        for p in (tank, cap_l, cap_r):
            s3d.material(p, "painted_metal", color=tank_c, roughness=0.34)
        # Motor head + cylinder fins + gauge mounted cleanly on top of tank
        top_tank_z = tank_cz + tank_d * 0.45
        motor = s3d.at(s3d.box(f"{name}_motor", 230.0, 180.0, 195.0), x=-60.0, z=top_tank_z)
        head = s3d.at(s3d.cylinder(f"{name}_head", d=115.0, h=145.0), x=120.0, z=top_tank_z)
        gauge = s3d.at(s3d.cylinder(f"{name}_gauge", d=64.0, h=22.0), x=140.0, y=-75.0, z=top_tank_z + 105.0, rx=90)
        s3d.material(motor, "painted_metal", color="#1e242b", roughness=0.42)
        s3d.material(head, "aluminium", color="#b8c0c8", roughness=0.32)
        s3d.material(gauge, "ceramic", color="#f8fafc", roughness=0.3)
        # Axle + 2 rear rubber wheels + front rubber support foot + tubular pull handle
        axle = s3d.at(s3d.cylinder(f"{name}_axle", d=22.0, h=D * 0.80), x=-tank_len * 0.34, y=-D * 0.40, z=wheel_d / 2.0, rx=-90)
        w1 = s3d.at(s3d.cylinder(f"{name}_w1", d=wheel_d, h=42.0), x=-tank_len * 0.34, y=-D * 0.40, z=wheel_d / 2.0, rx=90)
        w2 = s3d.at(s3d.cylinder(f"{name}_w2", d=wheel_d, h=42.0), x=-tank_len * 0.34, y=D * 0.40 + 42.0, z=wheel_d / 2.0, rx=90)
        foot = s3d.at(s3d.box(f"{name}_foot", 68.0, D * 0.56, wheel_d * 0.62), x=tank_len * 0.32, z=0.0)
        hdl_l = s3d.at(s3d.box(f"{name}_hdll", 24.0, 24.0, 210.0), x=-tank_len * 0.44, y=-D * 0.22, z=tank_cz)
        hdl_r = s3d.at(s3d.box(f"{name}_hdlr", 24.0, 24.0, 210.0), x=-tank_len * 0.44, y=D * 0.22, z=tank_cz)
        hdl_top = s3d.at(s3d.box(f"{name}_hdlt", 26.0, D * 0.48, 24.0), x=-tank_len * 0.44, z=tank_cz + 200.0)
        s3d.material(axle, "brushed_steel", color="#94a3b8", roughness=0.35)
        for p in (w1, w2, foot):
            s3d.material(p, "rubber", color="#1f2329", roughness=0.82)
        for p in (hdl_l, hdl_r, hdl_top):
            s3d.material(p, "painted_metal", color="#374151", roughness=0.4)
        return s3d.assembly(name, tank, cap_l, cap_r, motor, head, gauge, axle, w1, w2, foot, hdl_l, hdl_r, hdl_top)

    if kind == "workshop_stool":
        seat_c = _hex(color, "#b83227")
        frame_c = _hex(accent_color, "#374151")
        seat_d = min(W, D) * 0.86
        seat = s3d.at(s3d.cylinder(f"{name}_seat", d=seat_d, h=54.0), z=H - 54.0)
        s3d.material(seat, "leather", color=seat_c, roughness=0.45)
        legs = []
        rr = seat_d * 0.40
        for i in range(4):
            ang = math.radians(45 + i * 90)
            lg = s3d.at(s3d.cylinder(f"{name}_lg{i}", d=24.0, h=H - 50.0), x=rr * math.cos(ang), y=rr * math.sin(ang), z=0.0)
            s3d.material(lg, "chrome", color=frame_c, roughness=0.32)
            legs.append(lg)
        ring = s3d.at(s3d.torus(f"{name}_ring", d=seat_d * 0.84, d_wire=18.0), z=215.0)
        s3d.material(ring, "chrome", color="#cbd5e1", roughness=0.28)
        return s3d.assembly(name, seat, *legs, ring)

    if kind == "cafe_counter":
        wood_c = _hex(color, "#8f5e36")
        top_c = _hex(accent_color, "#e8e4dc")
        body = s3d.at(s3d.box(f"{name}_body", W, D - 40.0, H - 44.0), z=0.0)
        top = s3d.at(s3d.fillet(s3d.box(f"{name}_top", W + 30.0, D + 20.0, 44.0), r=5.0), z=H - 44.0)
        s3d.material(body, "oak", color=wood_c, roughness=0.5)
        s3d.material(top, "marble", color=top_c, roughness=0.25)
        # Decorative vertical slats on front (-Y)
        slats = []
        n_sl = max(10, int(W // 95))
        for i in range(n_sl):
            sx = -W / 2.0 + 48.0 + i * ((W - 96.0) / max(n_sl - 1, 1))
            sl = s3d.at(s3d.box(f"{name}_sl{i}", 34.0, 20.0, H - 120.0), x=sx, y=-(D - 40.0) / 2.0 - 10.0, z=40.0)
            s3d.material(sl, "walnut", color="#684224", roughness=0.46)
            slats.append(sl)
        # Espresso machine on counter
        esp = s3d.at(s3d.box(f"{name}_esp", 380.0, 320.0, 310.0), x=-W * 0.24, y=20.0, z=H)
        s3d.material(esp, "brushed_steel", color="#c6ced6", roughness=0.28)
        return s3d.assembly(name, body, top, *slats, esp)

    if kind == "bar_stool":
        seat_c = _hex(color, "#8c5c34")
        seat_d = min(W, D) * 0.84
        seat = s3d.at(s3d.cylinder(f"{name}_seat", d=seat_d, h=38.0), z=H - 38.0)
        s3d.material(seat, "walnut", color=seat_c, roughness=0.42)
        legs = []
        rr = seat_d * 0.38
        for i in range(4):
            ang = math.radians(45 + i * 90)
            lg = s3d.at(s3d.cylinder(f"{name}_lg{i}", d=22.0, h=H - 34.0), x=rr * math.cos(ang), y=rr * math.sin(ang), z=0.0)
            s3d.material(lg, "painted_metal", color="#232830", roughness=0.38)
            legs.append(lg)
        ring = s3d.at(s3d.torus(f"{name}_ring", d=seat_d * 0.80, d_wire=16.0), z=255.0)
        s3d.material(ring, "brass", color="#cfa349", roughness=0.28)
        return s3d.assembly(name, seat, *legs, ring)

    # ---- E20 V2 CANONICAL TABLETOP PROPS (STRICTLY FLAT ON Z = 0.0!) ----
    if kind == "laptop":
        alu_c = _hex(color, "#c8cfd8")
        base = s3d.fillet(s3d.box(f"{name}_base", W, D, 16.0), r=3.0)
        kb = s3d.at(s3d.box(f"{name}_kb", W * 0.84, D * 0.44, 4.0), y=D * 0.08, z=15.0)
        tp = s3d.at(s3d.box(f"{name}_tp", W * 0.30, D * 0.24, 3.0), y=-D * 0.28, z=15.0)
        lid_h = min(H - 16.0, D * 0.92)
        lid = s3d.at(s3d.box(f"{name}_lid", W, 12.0, lid_h), y=D / 2.0 - 12.0, z=14.0, rx=-14)
        scr = s3d.at(s3d.box(f"{name}_scr", W - 26.0, 6.0, lid_h - 24.0), y=D / 2.0 - 17.0, z=24.0, rx=-14)
        for p in (base, lid):
            s3d.material(p, "aluminium", color=alu_c, roughness=0.28)
        s3d.material(kb, "plastic", color="#1e222a", roughness=0.45)
        s3d.material(tp, "aluminium", color="#aeb6c0", roughness=0.32)
        s3d.material(scr, "light", color="#7dd3fc", emission=1.8)
        return s3d.assembly(name, base, kb, tp, lid, scr)

    if kind == "stacked_books":
        # 4 hardcover books lying STRICTLY FLAT horizontally (never standing upright!)
        colors = ["#a83b32", "#2b5e54", "#365078", "#c88a2e"]
        books = []
        z_cur = 0.0
        for bi, (scale_f, bh, yaw_off, col) in enumerate([(1.0, 30.0, 0.0, colors[0]), (0.94, 28.0, 7.0, colors[1]), (0.88, 26.0, -9.0, colors[2]), (0.82, 24.0, 4.0, colors[3])]):
            bw, bd = W * scale_f, D * scale_f
            cover = s3d.at(s3d.box(f"{name}_cov{bi}", bw, bd, bh), z=z_cur, rz=yaw_off)
            pages = s3d.at(s3d.box(f"{name}_pg{bi}", bw - 14.0, bd - 10.0, bh - 7.0), x=4.0, z=z_cur + 3.5, rz=yaw_off)
            s3d.material(cover, "fabric", color=col, roughness=0.70)
            s3d.material(pages, "fabric", color="#f2eadc", roughness=0.85)
            books.extend([cover, pages])
            z_cur += bh
        return s3d.assembly(name, *books)

    if kind == "toolbox":
        box_c = _hex(color, "#c92a2a")
        base_h = H * 0.56
        lid_h = H * 0.24
        base = s3d.box(f"{name}_base", W, D, base_h)
        lid = s3d.at(s3d.fillet(s3d.box(f"{name}_lid", W + 6.0, D + 6.0, lid_h), r=6.0), z=base_h)
        s3d.material(base, "painted_metal", color=box_c, roughness=0.35)
        s3d.material(lid, "painted_metal", color="#b02222", roughness=0.35)
        clasp1 = s3d.at(s3d.box(f"{name}_c1", 28.0, 14.0, 42.0), x=-W * 0.26, y=-D / 2.0 - 5.0, z=base_h - 14.0)
        clasp2 = s3d.at(s3d.box(f"{name}_c2", 28.0, 14.0, 42.0), x=W * 0.26, y=-D / 2.0 - 5.0, z=base_h - 14.0)
        h_l = s3d.at(s3d.box(f"{name}_hl", 18.0, 18.0, H * 0.20), x=-W * 0.24, z=base_h + lid_h)
        h_r = s3d.at(s3d.box(f"{name}_hr", 18.0, 18.0, H * 0.20), x=W * 0.24, z=base_h + lid_h)
        h_bar = s3d.at(s3d.cylinder(f"{name}_hb", d=22.0, h=W * 0.52), z=base_h + lid_h + H * 0.18, ry=90)
        for p in (clasp1, clasp2, h_l, h_r, h_bar):
            s3d.material(p, "chrome", color="#d8dee6", roughness=0.25)
        return s3d.assembly(name, base, lid, clasp1, clasp2, h_l, h_r, h_bar)

    if kind == "desk_lamp":
        shade_c = _hex(color, "#1d6b4b")
        base = s3d.cylinder(f"{name}_base", d=min(W, 145.0), h=26.0)
        stem = s3d.at(s3d.cylinder(f"{name}_stem", d=20.0, h=H - 120.0), z=26.0)
        shade = s3d.at(s3d.fillet(s3d.box(f"{name}_shade", W, D * 0.65, 88.0), r=14.0), y=-12.0, z=H - 108.0)
        bulb = s3d.at(s3d.sphere(f"{name}_bulb", d=58.0), y=-12.0, z=H - 122.0)
        s3d.material(base, "brass", color="#cfa349", roughness=0.28)
        s3d.material(stem, "brass", color="#cfa349", roughness=0.28)
        s3d.material(shade, "glossy_plastic", color=shade_c, roughness=0.22)
        s3d.material(bulb, "light", color="#ffdfa3", emission=4.2)
        return s3d.assembly(name, base, stem, shade, bulb)

    if kind == "coffee_mug":
        mug_c = _hex(color, "#f2eee6")
        diam = min(W * 0.80, D)
        body = s3d.cylinder(f"{name}_body", d=diam, h=H)
        coffee = s3d.at(s3d.cylinder(f"{name}_cof", d=diam - 14.0, h=8.0), z=H - 12.0)
        handle = s3d.at(s3d.box(f"{name}_hdl", 28.0, 14.0, H * 0.56), x=diam / 2.0 + 10.0, z=H * 0.22)
        s3d.material(body, "ceramic", color=mug_c, roughness=0.30)
        s3d.material(handle, "ceramic", color=mug_c, roughness=0.30)
        s3d.material(coffee, "glossy_plastic", color="#3b2314", roughness=0.15)
        return s3d.assembly(name, body, coffee, handle)

    if kind == "globe":
        base = s3d.cylinder(f"{name}_base", d=min(W * 0.68, 145.0), h=28.0)
        stem = s3d.at(s3d.cylinder(f"{name}_stem", d=20.0, h=64.0), z=28.0)
        sphere_d = min(W * 0.88, H * 0.62)
        orb = s3d.at(s3d.sphere(f"{name}_orb", d=sphere_d), z=92.0 + sphere_d * 0.5)
        ring = s3d.at(s3d.torus(f"{name}_merid", d=sphere_d + 22.0, d_wire=12.0), z=92.0 + sphere_d * 0.5, rx=90, ry=23)
        s3d.material(base, "walnut", color="#694325", roughness=0.45)
        s3d.material(stem, "brass", color="#cfa349", roughness=0.28)
        s3d.material(ring, "brass", color="#cfa349", roughness=0.28)
        s3d.material(orb, "ceramic", color="#3a7ca5", roughness=0.35)
        return s3d.assembly(name, base, stem, orb, ring)

    # Fallback accent block
    ob = s3d.box(name, W, D, H)
    s3d.material(ob, "oak", color=_hex(color, "#b58555"))
    return s3d.assembly(name, ob)


def build_room_from_layout(layout: dict[str, Any]) -> Any:
    """Compile a modular room layout dict (floor + tabletop items) into a single sand3d assembly."""
    room = layout.get("room") or {}
    room_w = float(room.get("width_mm", 3600.0))
    room_d = float(room.get("depth_mm", 3600.0))
    wall_h = float(room.get("height_mm", 2350.0))
    mood = str(room.get("lighting", "cozy")).lower()
    theme = str(room.get("theme") or "default").lower()

    shell = build_room_shell(
        room_w=room_w,
        room_d=room_d,
        wall_h=wall_h,
        wall_color=room.get("wall_color", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["wall_color"]),
        floor_color=room.get("floor_color", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["floor_color"]),
        floor_material=room.get("floor_material", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["floor_material"]),
        trim_color=room.get("trim_color", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["trim_color"]),
        accent_light_color=room.get("window_light_color", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["window_light_color"]),
        window_wall=str(room.get("window_wall", THEME_PRESETS.get(theme, THEME_PRESETS["default"])["window_wall"])),
        neon_strip=bool(room.get("neon_strip", "neon" in mood or "gamer" in mood)),
        neon_color=room.get("neon_color", "#8b5cf6"),
        theme=theme,
        wall_art=room.get("wall_art"),
        board_type=str(room.get("board_type", "chalkboard")),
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
