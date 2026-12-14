"""Geometry-First Multi-Part p3d_kit Industrial-Design Archetypes (24 Families).

Each archetype generates clean, proportional, zero-floating-part parametric Python code
using `p3d_kit as pk` + `sand3d as s3d`, with randomized realistic dimensions, colors,
materials, and bilingual Thai/English descriptions for Track A v5 SFT training.

Strict coordinate & proportion conventions across ALL 24 archetypes:
  - `+Z` = UP, `-Y` = FRONT (facing viewer), `+X` = RIGHT, `-X` = LEFT
  - Bottom of final assembly rests cleanly at `Z = 0`
  - Every sub-part mathematically mates/overlaps (`>= 1 mm`) with its parent/neighbor
  - Clean uppercase parametric constants at top for live sliders & color pickers
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable


@dataclass
class ArchetypeSample:
    sample_id: str
    archetype: str
    category: str
    prompt_en: str
    prompt_th: str
    code: str
    is_ood_only: bool = False


def _pick(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]


def _ri(rng: random.Random, lo: int, hi: int) -> float:
    return float(rng.randint(lo, hi))


# ---------------------------------------------------------------------------
# 1. SPHERICAL COLLECTIBLES & BALLS (4 archetypes)
# ---------------------------------------------------------------------------
def gen_capture_sphere_classic(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 36, 48)
    top_hex, top_en, top_th = _pick(rng, [
        ("#e02424", "glossy crimson red", "สีแดงเงา"),
        ("#1d4ed8", "glossy cobalt blue", "สีน้ำเงินเงา"),
        ("#15803d", "glossy emerald green", "สีเขียวเงา"),
        ("#7e22ce", "glossy royal purple", "สีม่วงเงา"),
        ("#ea580c", "glossy tangerine orange", "สีส้มเงา"),
    ])
    bot_hex = _pick(rng, ["#f5f5f3", "#ecebe4", "#fafafa"])
    band_hex = _pick(rng, ["#1f2228", "#272a30", "#181a1f"])
    btn_outer_r = round(r * rng.uniform(0.27, 0.31), 1)
    btn_inner_r = round(btn_outer_r * 0.58, 1)
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BALL_R = {r}
SEAM_DEG = 4.5
BTN_OUTER_R = {btn_outer_r}
BTN_INNER_R = {btn_inner_r}
TOP_COLOR = "{top_hex}"
BOT_COLOR = "{bot_hex}"
BAND_COLOR = "{band_hex}"


def build():
    # Inner dark core creates a crisp recessed equatorial groove between top and bottom domes
    inner_core = pk.bevel_cyl("equator_core", r=BALL_R - 1.6, h=BALL_R * 0.24, bevel=1.5, center_z=True)
    pk.pbr(inner_core, "matte_rubber", color=BAND_COLOR)

    top_dome = pk.dome("top_dome", r=BALL_R, half="top", start_deg=SEAM_DEG, end_deg=90.0, segs=64)
    pk.pbr(top_dome, "glossy_plastic", color=TOP_COLOR)

    bot_dome = pk.dome("bottom_dome", r=BALL_R, half="bottom", start_deg=SEAM_DEG, end_deg=90.0, segs=64)
    pk.pbr(bot_dome, "glossy_plastic", color=BOT_COLOR)

    belt = pk.torus("equator_belt", major_r=BALL_R - 1.2, minor_r=2.8, axis="z")
    pk.pbr(belt, "matte_rubber", color=BAND_COLOR)

    btn_bezel = pk.rounded_ring("button_bezel", outer_r=BTN_OUTER_R, inner_r=BTN_INNER_R + 1.4, h=8.0, bevel=1.0, center_z=True)
    pk.pbr(btn_bezel, "matte_rubber", color=BAND_COLOR)
    pk.place(btn_bezel, y=-(BALL_R - 2.0), z=0.0, rx=90)

    btn_ring = pk.bevel_cyl("button_backing", r=BTN_INNER_R + 1.8, h=7.5, bevel=1.0, center_z=True)
    pk.pbr(btn_ring, "satin_plastic", color=BOT_COLOR)
    pk.place(btn_ring, y=-(BALL_R - 1.5), z=0.0, rx=90)

    btn_center = pk.bevel_cyl("button_center", r=BTN_INNER_R, h=6.0, bevel=1.2, center_z=True)
    pk.pbr(btn_center, "glossy_plastic", color="#ffffff")
    pk.place(btn_center, y=-(BALL_R + 0.8), z=0.0, rx=90)

    root = pk.group("capture_ball", inner_core, top_dome, bot_dome, belt, btn_bezel, btn_ring, btn_center)
    pk.place(root, z=BALL_R)
    return root
'''
    return ArchetypeSample(
        f"p3d_capture_classic_{idx:03d}", "capture_sphere_classic", "spherical_collectible",
        f"Classic multi-part 3D Pokeball / capture sphere with {top_en} top hemisphere, white bottom hemisphere, recessed matte black equatorial band, and 2-layer front button.",
        f"โปเกบอลทรงกลม 3D แยกชิ้นส่วนจริง ฝาบน{top_th} ฝาล่างสีขาวเงา แถบคาดกลางสีดำด้าน และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        code,
    )


def gen_capture_sphere_h_band(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 38, 48)
    top_hex = _pick(rng, ["#2b2d32", "#35373c", "#1e2026"])
    stripe_hex, stripe_en, stripe_th = _pick(rng, [
        ("#eab308", "vibrant yellow", "สีเหลืองสด"),
        ("#e3b442", "golden yellow", "สีเหลืองทอง"),
        ("#f59e0b", "amber gold", "สีเหลืองอำพัน"),
    ])
    bot_hex = _pick(rng, ["#f2f0ea", "#e8e6e0", "#fafafa"])
    band_hex = "#1b1d22"
    btn_outer_r = round(r * rng.uniform(0.27, 0.30), 1)
    btn_inner_r = round(btn_outer_r * 0.56, 1)
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BALL_R = {r}
SEAM_DEG = 4.5
STRIPE_T = 1.6
BTN_OUTER_R = {btn_outer_r}
BTN_INNER_R = {btn_inner_r}
TOP_COLOR = "{top_hex}"
STRIPE_COLOR = "{stripe_hex}"
BOT_COLOR = "{bot_hex}"
BAND_COLOR = "{band_hex}"


def build():
    # Recessed black equatorial core & belt
    inner_core = pk.bevel_cyl("equator_core", r=BALL_R - 1.5, h=BALL_R * 0.24, bevel=1.4, center_z=True)
    pk.pbr(inner_core, "matte_rubber", color=BAND_COLOR)

    top_dome = pk.dome("top_dome", r=BALL_R, half="top", start_deg=SEAM_DEG, end_deg=90.0, segs=64)
    pk.pbr(top_dome, "glossy_plastic", color=TOP_COLOR)

    bot_dome = pk.dome("bottom_dome", r=BALL_R, half="bottom", start_deg=SEAM_DEG, end_deg=90.0, segs=64)
    pk.pbr(bot_dome, "glossy_plastic", color=BOT_COLOR)

    belt = pk.torus("equator_belt", major_r=BALL_R - 1.2, minor_r=2.8, axis="z")
    pk.pbr(belt, "matte_rubber", color=BAND_COLOR)

    # Connected yellow H-band hugging the upper dome: left front-to-back arch, right front-to-back arch, AND top crown crossbar!
    h_left_front = pk.spherical_patch("h_left_front", r=BALL_R, lat_min=6.0, lat_max=78.0, lon_min=-54.0, lon_max=-26.0, thickness=STRIPE_T)
    h_right_front = pk.spherical_patch("h_right_front", r=BALL_R, lat_min=6.0, lat_max=78.0, lon_min=26.0, lon_max=54.0, thickness=STRIPE_T)
    h_left_back = pk.spherical_patch("h_left_back", r=BALL_R, lat_min=6.0, lat_max=78.0, lon_min=-154.0, lon_max=-126.0, thickness=STRIPE_T)
    h_right_back = pk.spherical_patch("h_right_back", r=BALL_R, lat_min=6.0, lat_max=78.0, lon_min=126.0, lon_max=154.0, thickness=STRIPE_T)
    # Crossbar & crown bridge seamlessly joining left and right arches into a continuous H over the top dome!
    h_cross_front = pk.spherical_patch("h_cross_front", r=BALL_R, lat_min=60.0, lat_max=89.0, lon_min=-54.0, lon_max=54.0, thickness=STRIPE_T)
    h_cross_back = pk.spherical_patch("h_cross_back", r=BALL_R, lat_min=60.0, lat_max=89.0, lon_min=126.0, lon_max=234.0, thickness=STRIPE_T)
    h_crown_l = pk.spherical_patch("h_crown_left", r=BALL_R, lat_min=64.0, lat_max=89.0, lon_min=-154.0, lon_max=-26.0, thickness=STRIPE_T)
    h_crown_r = pk.spherical_patch("h_crown_right", r=BALL_R, lat_min=64.0, lat_max=89.0, lon_min=26.0, lon_max=154.0, thickness=STRIPE_T)
    h_parts = [h_left_front, h_right_front, h_left_back, h_right_back, h_cross_front, h_cross_back, h_crown_l, h_crown_r]
    pk.pbr(h_parts, "glossy_plastic", color=STRIPE_COLOR)

    # 2-layer front button assembly facing -Y at equator
    btn_bezel = pk.rounded_ring("button_bezel", outer_r=BTN_OUTER_R, inner_r=BTN_INNER_R + 1.5, h=8.0, bevel=1.0, center_z=True)
    pk.pbr(btn_bezel, "matte_rubber", color=BAND_COLOR)
    pk.place(btn_bezel, y=-(BALL_R - 2.0), z=0.0, rx=90)

    btn_mid = pk.bevel_cyl("button_mid_ring", r=BTN_INNER_R + 2.0, h=7.5, bevel=1.0, center_z=True)
    pk.pbr(btn_mid, "satin_plastic", color=BOT_COLOR)
    pk.place(btn_mid, y=-(BALL_R - 1.5), z=0.0, rx=90)

    btn_center = pk.bevel_cyl("button_center", r=BTN_INNER_R, h=6.0, bevel=1.2, center_z=True)
    pk.pbr(btn_center, "glossy_plastic", color="#ffffff")
    pk.place(btn_center, y=-(BALL_R + 0.8), z=0.0, rx=90)

    root = pk.group("ultra_ball", inner_core, top_dome, bot_dome, belt, *h_parts, btn_bezel, btn_mid, btn_center)
    pk.place(root, z=BALL_R)
    return root
'''
    return ArchetypeSample(
        f"p3d_capture_hband_{idx:03d}", "capture_sphere_h_band", "spherical_collectible",
        f"Ultra Ball multi-part 3D sphere with charcoal-black top dome, connected {stripe_en} H-shaped band arching and bridging across the top, glossy white lower dome, black equatorial groove, and 2-layer front button.",
        f"Ultra Ball ทรงกลม 3D แยกชิ้นส่วนจริง ฝาบนสีดำเข้มมีลายตัว H {stripe_th}โค้งแนบผิวเชื่อมคานด้านบนครบ ฝาล่างสีขาว แถบคาดกลางสีดำ และปุ่มกด 2 ชั้นตรงกลางด้านหน้า",
        code,
    )


def gen_capture_sphere_striped(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 38, 46)
    top_hex, accent_hex, name_en, name_th = _pick(rng, [
        ("#2563eb", "#dc2626", "blue top dome with twin raised red side wing-stripes", "ฝาบนสีน้ำเงินพร้อมแถบครีบสีแดง 2 ข้าง"),
        ("#7c3aed", "#ec4899", "purple top dome with twin raised pink oval patches", "ฝาบนสีม่วงพร้อมปุ่มโค้งสีชมพู 2 ข้าง"),
        ("#0f766e", "#f59e0b", "teal top dome with twin raised amber crest strips", "ฝาบนสีเขียวน้ำทะเลพร้อมแถบสีทอง 2 ข้าง"),
    ])
    btn_r = round(r * 0.28, 1)
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BALL_R = {r}
BTN_OUTER_R = {btn_r}
TOP_COLOR = "{top_hex}"
ACCENT_COLOR = "{accent_hex}"
BOT_COLOR = "#f4f4f2"
BAND_COLOR = "#1e2025"


def build():
    core = pk.bevel_cyl("equator_core", r=BALL_R - 1.5, h=BALL_R * 0.22, bevel=1.2, center_z=True)
    pk.pbr(core, "matte_rubber", color=BAND_COLOR)

    top_dome = pk.dome("top_dome", r=BALL_R, half="top", start_deg=4.5, end_deg=90.0, segs=64)
    pk.pbr(top_dome, "glossy_plastic", color=TOP_COLOR)

    bot_dome = pk.dome("bottom_dome", r=BALL_R, half="bottom", start_deg=4.5, end_deg=90.0, segs=64)
    pk.pbr(bot_dome, "glossy_plastic", color=BOT_COLOR)

    belt = pk.torus("equator_belt", major_r=BALL_R - 1.2, minor_r=2.8, axis="z")
    pk.pbr(belt, "matte_rubber", color=BAND_COLOR)

    wing_l = pk.spherical_patch("wing_left", r=BALL_R, lat_min=22.0, lat_max=66.0, lon_min=-68.0, lon_max=-26.0, thickness=2.6)
    wing_r = pk.spherical_patch("wing_right", r=BALL_R, lat_min=22.0, lat_max=66.0, lon_min=26.0, lon_max=68.0, thickness=2.6)
    pk.pbr([wing_l, wing_r], "glossy_plastic", color=ACCENT_COLOR)

    bezel = pk.rounded_ring("btn_bezel", outer_r=BTN_OUTER_R, inner_r=BTN_OUTER_R * 0.62, h=8.0, bevel=1.0, center_z=True)
    pk.pbr(bezel, "matte_rubber", color=BAND_COLOR)
    pk.place(bezel, y=-(BALL_R - 2.0), z=0.0, rx=90)

    btn = pk.bevel_cyl("btn_center", r=BTN_OUTER_R * 0.56, h=7.5, bevel=1.2, center_z=True)
    pk.pbr(btn, "glossy_plastic", color="#ffffff")
    pk.place(btn, y=-(BALL_R + 0.5), z=0.0, rx=90)

    root = pk.group("striped_capture_ball", core, top_dome, bot_dome, belt, wing_l, wing_r, bezel, btn)
    pk.place(root, z=BALL_R)
    return root
'''
    return ArchetypeSample(
        f"p3d_capture_striped_{idx:03d}", "capture_sphere_striped", "spherical_collectible",
        f"Multi-part 3D stylized capture ball with {name_en}, glossy white lower dome, matte black equatorial belt, and front 2-layer button.",
        f"ลูกบอลสะสม 3D แยกชิ้นส่วนจริง {name_th} ฝาล่างสีขาว แถบคาดกลางสีดำ และปุ่มกดด้านหน้า",
        code,
    )


def gen_desktop_globe(rng: random.Random, idx: int) -> ArchetypeSample:
    globe_r = _ri(rng, 68, 92)
    base_r = round(globe_r * 0.68, 1)
    stem_h = round(globe_r * 0.52, 1)
    arc_r = round(globe_r + 12.0, 1)
    ocean_hex, land_hex = _pick(rng, [
        ("#1d4e89", "#4f772d"),
        ("#c9b99a", "#7f5539"),
        ("#1e3a5f", "#c9a24b"),
    ])
    metal_preset = _pick(rng, ["brass", "chrome"])
    metal_hex = "#d4a84f" if metal_preset == "brass" else "#d8dde3"
    center_z = round(18.0 + stem_h + arc_r, 1)
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

GLOBE_R = {globe_r}
BASE_R = {base_r}
STEM_H = {stem_h}
ARC_R = {arc_r}
CENTER_Z = {center_z}
OCEAN_COLOR = "{ocean_hex}"
LAND_COLOR = "{land_hex}"
METAL_COLOR = "{metal_hex}"


def build():
    base = pk.revolve("pedestal_base", [(0, 0), (BASE_R, 0), (BASE_R, 8), (BASE_R * 0.72, 18), (16, 22), (0, 22)], segs=64)
    pk.pbr(base, "wood_walnut", color="#5b3a24")

    stem = pk.revolve("pedestal_stem", [(0, 20), (14, 20), (9, 20 + STEM_H * 0.5), (13, 20 + STEM_H), (0, 20 + STEM_H)], segs=48)
    pk.pbr(stem, "{metal_preset}", color=METAL_COLOR)

    # C-shaped meridian arc cradling the globe from south pole to north pole along +X side
    pts = []
    for deg in range(-92, 95, 15):
        rad = math.radians(deg)
        pts.append((ARC_R * math.cos(rad), 0.0, CENTER_Z + ARC_R * math.sin(rad)))
    meridian = pk.tube_path("meridian_arc", pts, radius=4.5, segs=18)
    pk.pbr(meridian, "{metal_preset}", color=METAL_COLOR)

    # Axle rod passing cleanly from meridian poles through the globe
    axle = pk.bevel_cyl("globe_axle", r=3.5, h=ARC_R * 2.0 + 4.0, bevel=0.8, center_z=True)
    pk.pbr(axle, "{metal_preset}", color=METAL_COLOR)
    pk.place(axle, z=CENTER_Z)

    # Globe sphere + raised continent patches
    sphere = s3d.sphere("globe_sphere", d=GLOBE_R * 2.0)
    pk.pbr(sphere, "satin_plastic", color=OCEAN_COLOR)
    pk.place(sphere, z=CENTER_Z - GLOBE_R)

    cont1 = pk.spherical_patch("continent_eurasia", r=GLOBE_R, lat_min=10, lat_max=62, lon_min=-10, lon_max=85, thickness=1.4)
    cont2 = pk.spherical_patch("continent_americas", r=GLOBE_R, lat_min=-45, lat_max=55, lon_min=-125, lon_max=-65, thickness=1.4)
    cont3 = pk.spherical_patch("continent_africa", r=GLOBE_R, lat_min=-32, lat_max=28, lon_min=-18, lon_max=42, thickness=1.4)
    for c in (cont1, cont2, cont3):
        pk.pbr(c, "matte_plastic", color=LAND_COLOR)
        pk.place(c, z=CENTER_Z)

    return pk.group("desktop_globe", base, stem, meridian, axle, sphere, cont1, cont2, cont3)
'''
    return ArchetypeSample(
        f"p3d_globe_{idx:03d}", "desktop_globe", "spherical_collectible",
        "Desktop world globe with turned walnut pedestal base, metallic meridian C-arc cradle, pole axle, and multi-continent globe sphere.",
        "ลูกโลกตั้งโต๊ะ 3D แยกชิ้นส่วนจริง ฐานไม้วอลนัท ก้านโลหะโค้งครึ่งวงกลม แกนหมุนขั้วโลก และตัวลูกโลกพร้อมแผ่นทวีปนูน",
        code,
    )


# ---------------------------------------------------------------------------
# 2. CAMERAS & OPTICAL INSTRUMENTS (3 archetypes)
# ---------------------------------------------------------------------------
def gen_rangefinder_camera(rng: random.Random, idx: int) -> ArchetypeSample:
    body_w = _ri(rng, 128, 146)
    body_d = _ri(rng, 34, 42)
    body_h = _ri(rng, 70, 82)
    plate_h = round(body_h * 0.16, 1)
    # CRITICAL PROPORTION: Lens outer radius strictly <= 0.36 * body_h so it sits neatly on the body face!
    lens_r = round(body_h * rng.uniform(0.31, 0.36), 1)
    lens_l = round(body_d * rng.uniform(0.85, 1.15), 1)
    leather_hex, plate_preset, plate_hex = _pick(rng, [
        ("#1c1e22", "chrome", "#dde2e7"),
        ("#2a221d", "chrome", "#d9dee3"),
        ("#1f2328", "anodized_metal", "#2e3239"),
        ("#3d281c", "brass", "#cba24e"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BODY_W = {body_w}
BODY_D = {body_d}
BODY_H = {body_h}
PLATE_H = {plate_h}
LENS_R = {lens_r}
LENS_L = {lens_l}
LEATHER_COLOR = "{leather_hex}"
METAL_COLOR = "{plate_hex}"
BRASS_COLOR = "#d4a84f"


def build():
    # Bottom rectangular metal baseplate resting on Z = 0
    bot_plate = pk.bevel_box("bottom_plate", w=BODY_W + 1.5, d=BODY_D + 1.5, h=PLATE_H * 0.72, bevel=2.5)
    pk.pbr(bot_plate, "{plate_preset}", color=METAL_COLOR)
    z_bot_top = PLATE_H * 0.72

    # Main rectangular leather-wrapped body
    mid_h = BODY_H - z_bot_top - PLATE_H
    body = pk.bevel_box("leather_body", w=BODY_W, d=BODY_D, h=mid_h, bevel=3.5)
    pk.pbr(body, "leather", color=LEATHER_COLOR)
    pk.place(body, z=z_bot_top - 0.5)

    # Top rectangular metal top-plate (NEVER a ring!)
    z_top_base = BODY_H - PLATE_H
    top_plate = pk.bevel_box("top_plate", w=BODY_W + 1.5, d=BODY_D + 1.5, h=PLATE_H, bevel=2.5)
    pk.pbr(top_plate, "{plate_preset}", color=METAL_COLOR)
    pk.place(top_plate, z=z_top_base - 0.5)

    # Front lens assembly pointing straight FRONT (-Y) via rx=90, centered cleanly on body face!
    lens_z = z_bot_top + mid_h * 0.48
    lens_mount = pk.bevel_cyl("lens_mount", r=LENS_R + 3.0, h=6.0, bevel=1.2, center_z=True)
    pk.pbr(lens_mount, "chrome", color="#dfe4ea")
    pk.place(lens_mount, x=-4.0, y=-(BODY_D * 0.5 + 1.5), z=lens_z, rx=90)

    lens_barrel = pk.bevel_cyl("lens_barrel", r=LENS_R, h=LENS_L, bevel=1.8, center_z=True)
    pk.pbr(lens_barrel, "anodized_metal", color="#22252b")
    pk.place(lens_barrel, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.5), z=lens_z, rx=90)

    focus_ring = pk.rounded_ring("focus_ring", outer_r=LENS_R + 1.8, inner_r=LENS_R - 0.5, h=LENS_L * 0.36, bevel=0.8, center_z=True)
    pk.pbr(focus_ring, "matte_rubber", color="#16181c")
    pk.place(focus_ring, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.52), z=lens_z, rx=90)

    front_bezel = pk.rounded_ring("lens_front_bezel", outer_r=LENS_R, inner_r=LENS_R * 0.72, h=5.0, bevel=0.8, center_z=True)
    pk.pbr(front_bezel, "chrome", color="#dde2e7")
    pk.place(front_bezel, x=-4.0, y=-(BODY_D * 0.5 + LENS_L + 1.0), z=lens_z, rx=90)

    lens_glass = pk.bevel_cyl("lens_glass", r=LENS_R * 0.74, h=3.0, bevel=1.0, center_z=True)
    pk.pbr(lens_glass, "tinted_glass", color="#1d3557")
    pk.place(lens_glass, x=-4.0, y=-(BODY_D * 0.5 + LENS_L + 0.2), z=lens_z, rx=90)

    # Front rectangular viewfinder window flush on upper-right of top plate
    vf_win = pk.bevel_box("viewfinder_window", w=16.0, d=4.0, h=9.0, bevel=1.0, center_z=True)
    pk.pbr(vf_win, "tinted_glass", color="#223344")
    pk.place(vf_win, x=BODY_W * 0.30, y=-(BODY_D * 0.5 + 0.8), z=z_top_base + PLATE_H * 0.45)

    # Top controls strictly on TOP (+Z = BODY_H)
    hot_shoe = pk.bevel_box("hot_shoe", w=20.0, d=18.0, h=4.0, bevel=0.8)
    pk.pbr(hot_shoe, "brushed_steel", color="#c9cfd6")
    pk.place(hot_shoe, x=0.0, y=0.0, z=BODY_H - 1.0)

    mode_dial = pk.bevel_cyl("mode_dial", r=9.5, h=8.0, bevel=1.2)
    pk.pbr(mode_dial, "anodized_metal", color="#2b2f36")
    pk.place(mode_dial, x=BODY_W * 0.22, y=0.0, z=BODY_H - 1.0)

    rewind_knob = pk.bevel_cyl("rewind_knob", r=8.0, h=7.0, bevel=1.0)
    pk.pbr(rewind_knob, "{plate_preset}", color=METAL_COLOR)
    pk.place(rewind_knob, x=-BODY_W * 0.36, y=0.0, z=BODY_H - 1.0)

    shutter = pk.bevel_cyl("shutter_button", r=5.2, h=7.5, bevel=1.2)
    pk.pbr(shutter, "brass", color=BRASS_COLOR)
    pk.place(shutter, x=BODY_W * 0.36, y=-4.0, z=BODY_H - 1.0)

    return pk.group(
        "retro_rangefinder_camera",
        bot_plate, body, top_plate, lens_mount, lens_barrel, focus_ring,
        front_bezel, lens_glass, vf_win, hot_shoe, mode_dial, rewind_knob, shutter,
    )
'''
    return ArchetypeSample(
        f"p3d_rangefinder_cam_{idx:03d}", "rangefinder_camera", "camera_optics",
        "Retro Leica-style 35mm film rangefinder camera with rectangular leather-wrapped body, polished rectangular metal top and bottom plates, proportionally sized front-facing cylindrical lens barrel with rubber focus ring and tinted glass, viewfinder window, top mode dial, rewind knob, and brass shutter button.",
        "กล้องถ่ายรูปฟิล์มเรโทรสไตล์ไลก้า ตัวบอดี้สี่เหลี่ยมหุ้มหนังสีดำด้าน แผ่นบนและล่างเป็นโลหะสี่เหลี่ยมขัดเงา เลนส์ทรงกระบอกสัดส่วนสมจริงยื่นด้านหน้า (-Y) พร้อมกระจกเลนส์และวงแหวนปรับโฟกัส ช่องมองภาพ แป้นหมุนตั้งค่า และปุ่มชัตเตอร์ทองเหลืองด้านบน (+Z)",
        code,
    )


def gen_dslr_camera(rng: random.Random, idx: int) -> ArchetypeSample:
    body_w = _ri(rng, 130, 148)
    body_d = _ri(rng, 44, 52)
    body_h = _ri(rng, 88, 98)
    lens_r = round(body_h * rng.uniform(0.32, 0.36), 1)
    lens_l = round(body_d * rng.uniform(1.1, 1.5), 1)
    accent_hex = _pick(rng, ["#dc2626", "#d4a84f", "#2563eb"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BODY_W = {body_w}
BODY_D = {body_d}
BODY_H = {body_h}
LENS_R = {lens_r}
LENS_L = {lens_l}
BODY_COLOR = "#1c1f24"
ACCENT_COLOR = "{accent_hex}"


def build():
    body = pk.bevel_box("camera_body", w=BODY_W, d=BODY_D, h=BODY_H, bevel=5.0)
    pk.pbr(body, "matte_plastic", color=BODY_COLOR)

    # Ergonomic right-hand grip protruding forward (-Y) on +X side
    grip = pk.bevel_cyl("hand_grip", r=18.0, h=BODY_H - 6.0, bevel=3.5)
    pk.pbr(grip, "matte_rubber", color="#15171b")
    pk.place(grip, x=BODY_W * 0.42, y=-BODY_D * 0.36, z=3.0)

    # Central pentaprism viewfinder hump on top (+Z)
    prism = pk.bevel_box("pentaprism_hump", w=46.0, d=BODY_D * 0.85, h=24.0, bevel=5.0)
    pk.pbr(prism, "matte_plastic", color=BODY_COLOR)
    pk.place(prism, x=-4.0, y=2.0, z=BODY_H - 4.0)

    # Front zoom lens protruding -Y
    lz = BODY_H * 0.48
    lens_base = pk.bevel_cyl("lens_base", r=LENS_R + 2.5, h=LENS_L * 0.45, bevel=1.5, center_z=True)
    pk.pbr(lens_base, "anodized_metal", color="#22262d")
    pk.place(lens_base, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.2), z=lz, rx=90)

    lens_front = pk.bevel_cyl("lens_front", r=LENS_R, h=LENS_L * 0.65, bevel=1.5, center_z=True)
    pk.pbr(lens_front, "anodized_metal", color="#1b1e24")
    pk.place(lens_front, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.65), z=lz, rx=90)

    accent_ring = pk.rounded_ring("lens_accent_ring", outer_r=LENS_R + 1.0, inner_r=LENS_R - 0.5, h=4.0, bevel=0.5, center_z=True)
    pk.pbr(accent_ring, "glossy_plastic", color=ACCENT_COLOR)
    pk.place(accent_ring, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.85), z=lz, rx=90)

    glass = pk.bevel_cyl("lens_glass", r=LENS_R * 0.78, h=3.0, bevel=0.8, center_z=True)
    pk.pbr(glass, "tinted_glass", color="#162942")
    pk.place(glass, x=-4.0, y=-(BODY_D * 0.5 + LENS_L * 0.96), z=lz, rx=90)

    dial = pk.bevel_cyl("mode_dial", r=10.5, h=8.0, bevel=1.2)
    pk.pbr(dial, "anodized_metal", color="#2b3038")
    pk.place(dial, x=-BODY_W * 0.32, y=0.0, z=BODY_H - 1.0)

    shutter = pk.bevel_cyl("shutter_btn", r=5.5, h=6.0, bevel=1.0)
    pk.pbr(shutter, "chrome", color="#d8dde3")
    pk.place(shutter, x=BODY_W * 0.42, y=-BODY_D * 0.42, z=BODY_H - 4.0)

    return pk.group("dslr_camera", body, grip, prism, lens_base, lens_front, accent_ring, glass, dial, shutter)
'''
    return ArchetypeSample(
        f"p3d_dslr_cam_{idx:03d}", "dslr_camera", "camera_optics",
        "Modern DSLR digital camera with matte black body, ergonomic right hand grip, top pentaprism hump, protruding front zoom lens with colored accent ring and dark glass, mode dial, and shutter button.",
        "กล้อง DSLR ดิจิทัล 3D แยกชิ้นส่วน ตัวบอดี้สีดำด้านพร้อมกริปจับมือขวา โหนกช่องมองภาพด้านบน เลนส์ซูมยื่นด้านหน้าพร้อมวงแหวนสีตกแต่งและกระจกเลนส์ แป้นหมุน และปุ่มชัตเตอร์",
        code,
    )


def gen_table_telescope(rng: random.Random, idx: int) -> ArchetypeSample:
    tube_l = _ri(rng, 210, 260)
    tube_r = _ri(rng, 20, 26)
    tripod_h = _ri(rng, 140, 180)
    tube_hex, preset = _pick(rng, [("#f4f4f2", "glossy_plastic"), ("#d4a84f", "brass"), ("#1e3a5f", "anodized_metal")])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

TUBE_L = {tube_l}
TUBE_R = {tube_r}
TRIPOD_H = {tripod_h}
TUBE_COLOR = "{tube_hex}"
METAL_COLOR = "#252930"


def build():
    # 3 splayed tripod legs meeting cleanly at the tripod hub
    legs = []
    foot_r = TRIPOD_H * 0.58
    for i in range(3):
        ang = math.radians(30 + i * 120)
        fx, fy = foot_r * math.cos(ang), foot_r * math.sin(ang)
        leg = pk.tube_path(f"tripod_leg_{{i+1}}", [(fx, fy, 4.0), (fx * 0.12, fy * 0.12, TRIPOD_H)], radius=5.5, subdiv=2)
        pk.pbr(leg, "anodized_metal", color=METAL_COLOR)
        legs.append(leg)

    hub = pk.bevel_cyl("tripod_hub", r=18.0, h=22.0, bevel=2.5)
    pk.pbr(hub, "anodized_metal", color=METAL_COLOR)
    pk.place(hub, z=TRIPOD_H - 10.0)

    yoke_post = pk.bevel_cyl("mount_post", r=8.0, h=30.0, bevel=1.5)
    pk.pbr(yoke_post, "chrome", color="#cfd5dc")
    pk.place(yoke_post, z=TRIPOD_H + 8.0)

    mount_z = TRIPOD_H + 38.0
    clamp = pk.rounded_ring("tube_clamp", outer_r=TUBE_R + 5.0, inner_r=TUBE_R - 1.0, h=24.0, bevel=1.2, center_z=True)
    pk.pbr(clamp, "anodized_metal", color=METAL_COLOR)
    pk.place(clamp, z=mount_z, rx=75)

    # Main optical tube tilted slightly upward toward -Y (front skyward)
    tube = pk.bevel_cyl("optical_tube", r=TUBE_R, h=TUBE_L, bevel=1.5, center_z=True)
    pk.pbr(tube, "{preset}", color=TUBE_COLOR)
    pk.place(tube, z=mount_z, rx=75)

    dew_shield = pk.bevel_cyl("dew_shield", r=TUBE_R + 3.5, h=48.0, bevel=1.5, center_z=True)
    pk.pbr(dew_shield, "anodized_metal", color=METAL_COLOR)
    off_f = TUBE_L * 0.5 + 16.0
    pk.place(dew_shield, y=-off_f * math.sin(math.radians(75)), z=mount_z + off_f * math.cos(math.radians(75)), rx=75)

    eyepiece = pk.bevel_cyl("eyepiece", r=TUBE_R * 0.45, h=36.0, bevel=1.2, center_z=True)
    pk.pbr(eyepiece, "anodized_metal", color="#1a1d22")
    off_b = TUBE_L * 0.5 + 14.0
    pk.place(eyepiece, y=off_b * math.sin(math.radians(75)), z=mount_z - off_b * math.cos(math.radians(75)), rx=75)

    return pk.group("table_telescope", *legs, hub, yoke_post, clamp, tube, dew_shield, eyepiece)
'''
    return ArchetypeSample(
        f"p3d_telescope_{idx:03d}", "table_telescope", "camera_optics",
        "Refractor astronomy telescope mounted on a 3-leg tripod with central hub, tilted optical tube, objective dew shield, and rear eyepiece.",
        "กล้องโทรทรรศน์ดูดาวตั้งขาตั้ง 3 ขา แยกชิ้นส่วน ท่อเลนส์เอียงชี้ขึ้น ปลอกกันแสงด้านหน้า เลนส์ตาด้านหลัง และฐานขาตั้ง",
        code,
    )


# ---------------------------------------------------------------------------
# 3. AUDIO & WEARABLES (4 archetypes)
# ---------------------------------------------------------------------------
def gen_over_ear_headphones(rng: random.Random, idx: int) -> ArchetypeSample:
    half_span = _ri(rng, 72, 86)  # Half-distance between left and right earcups along X!
    cup_r = _ri(rng, 38, 46)
    cup_z = round(cup_r + 8.0, 1)  # Bottom of earcup rests neatly above Z=0
    top_z = round(cup_z + half_span * 1.48, 1)
    body_hex, trim_preset, trim_hex, leather_hex = _pick(rng, [
        ("#1c1e22", "brass", "#d4a84f", "#2f241f"),
        ("#22252b", "chrome", "#d8dde3", "#1b1d21"),
        ("#e8e4dc", "brass", "#c9a048", "#8c5a3c"),
        ("#1e3a5f", "brushed_steel", "#c8ced6", "#2c2420"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

HALF_SPAN = {half_span}
CUP_R = {cup_r}
CUP_Z = {cup_z}
TOP_Z = {top_z}
BODY_COLOR = "{body_hex}"
TRIM_COLOR = "{trim_hex}"
LEATHER_COLOR = "{leather_hex}"


def build():
    # Continuous semicircular leather-wrapped headband arch spanning X from -HALF_SPAN to +HALF_SPAN!
    arch_pts = []
    for deg in range(180, -1, -15):
        rad = math.radians(deg)
        ax = HALF_SPAN * math.cos(rad)
        az = (CUP_Z + CUP_R * 0.72) + (TOP_Z - (CUP_Z + CUP_R * 0.72)) * math.sin(rad)
        arch_pts.append((ax, 0.0, az))
    headband = pk.tube_path("headband_arch", arch_pts, radius=11.0, segs=22, subdiv=4)
    pk.pbr(headband, "leather", color=LEATHER_COLOR)

    # Outer metal headband spine hugging the top arch
    spine_pts = [(p[0] * 1.03, 0.0, p[2] + 3.0) for p in arch_pts[1:-1]]
    spine = pk.tube_path("headband_metal_spine", spine_pts, radius=6.0, segs=18, subdiv=4)
    pk.pbr(spine, "{trim_preset}", color=TRIM_COLOR)

    parts = [headband, spine]
    for side, sx in (("left", -1.0), ("right", 1.0)):
        # Metal slider stem connecting headband end smoothly down into the earcup housing
        stem = pk.tube_path(
            f"slider_stem_{{side}}",
            [(sx * HALF_SPAN, 0.0, CUP_Z + CUP_R * 0.78), (sx * (HALF_SPAN + 4.0), 0.0, CUP_Z + CUP_R * 0.25), (sx * (HALF_SPAN + 2.0), 0.0, CUP_Z)],
            radius=5.5,
            segs=16,
            subdiv=3,
        )
        pk.pbr(stem, "{trim_preset}", color=TRIM_COLOR)

        # Outer earcup shell facing inward along X (rotated ry=90)
        shell = pk.bevel_cyl(f"earcup_shell_{{side}}", r=CUP_R, h=22.0, bevel=5.5, center_z=True)
        pk.pbr(shell, "matte_plastic", color=BODY_COLOR)
        pk.place(shell, x=sx * (HALF_SPAN - 4.0), y=0.0, z=CUP_Z, ry=90)

        # Decorative metallic trim ring around outer earcup face
        trim = pk.torus(f"earcup_trim_{{side}}", major_r=CUP_R * 0.78, minor_r=2.5, axis="x")
        pk.pbr(trim, "{trim_preset}", color=TRIM_COLOR)
        pk.place(trim, x=sx * (HALF_SPAN + 6.5), y=0.0, z=CUP_Z)

        # Outer cap disc inside trim ring
        cap = pk.bevel_cyl(f"earcup_cap_{{side}}", r=CUP_R * 0.72, h=4.0, bevel=1.2, center_z=True)
        pk.pbr(cap, "anodized_metal", color=BODY_COLOR)
        pk.place(cap, x=sx * (HALF_SPAN + 6.5), y=0.0, z=CUP_Z, ry=90)

        # Thick plush ear cushion torus facing inward toward the listener's head (axis="x")
        cushion = pk.torus(f"ear_cushion_{{side}}", major_r=CUP_R * 0.76, minor_r=11.5, axis="x")
        pk.pbr(cushion, "leather", color=LEATHER_COLOR)
        pk.place(cushion, x=sx * (HALF_SPAN - 17.5), y=0.0, z=CUP_Z)

        parts.extend([stem, shell, trim, cap, cushion])

    return pk.group("over_ear_headphones", *parts)
'''
    return ArchetypeSample(
        f"p3d_headphones_{idx:03d}", "over_ear_headphones", "audio_wearable",
        "Luxury over-ear studio headphones with wide leather-wrapped curved headband arch spanning left and right metal slider stems, inward-facing matte circular earcups, metallic trim rings, and thick plush circular ear cushions.",
        "หูฟังครอบหู Over-Ear หรูหรา แถบคาดหัวโค้งหุ้มหนังเชื่อมต่อก้านโลหะซ้ายขวา ถ้วยหูฟังซ้ายขวาหันเข้าหากันตกแต่งวงแหวนโลหะ และฟองน้ำหูฟังวงกลมหนานุ่ม",
        code,
    )


def gen_portable_speaker(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 175, 220)
    d = _ri(rng, 68, 86)
    h = _ri(rng, 78, 96)
    body_hex, grille_hex, accent_hex = _pick(rng, [
        ("#22262d", "#333942", "#d4a84f"),
        ("#f2efe9", "#c8c2b6", "#b88754"),
        ("#1f3a3d", "#2d4f52", "#c8754d"),
    ])
    driver_r = round(h * 0.34, 1)
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

SPK_W = {w}
SPK_D = {d}
SPK_H = {h}
DRIVER_R = {driver_r}
BODY_COLOR = "{body_hex}"
GRILLE_COLOR = "{grille_hex}"
ACCENT_COLOR = "{accent_hex}"


def build():
    # 4 rubber feet at Z=0
    feet = []
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        ft = pk.bevel_cyl(f"foot_{{i}}", r=9.0, h=5.0, bevel=1.2)
        pk.pbr(ft, "matte_rubber", color="#14161a")
        pk.place(ft, x=sx * (SPK_W * 0.38), y=sy * (SPK_D * 0.32), z=0.0)
        feet.append(ft)

    enclosure = pk.bevel_box("speaker_enclosure", w=SPK_W, d=SPK_D, h=SPK_H, bevel=10.0)
    pk.pbr(enclosure, "satin_plastic", color=BODY_COLOR)
    pk.place(enclosure, z=4.0)

    grille = pk.bevel_box("front_grille", w=SPK_W - 14.0, d=6.0, h=SPK_H - 14.0, bevel=3.0)
    pk.pbr(grille, "fabric", color=GRILLE_COLOR)
    pk.place(grille, y=-(SPK_D * 0.5 - 1.5), z=11.0)

    # Dual circular woofer trim rings & cones on front face (-Y)
    drivers = []
    for side, sx in (("left", -1.0), ("right", 1.0)):
        ring = pk.rounded_ring(f"woofer_ring_{{side}}", outer_r=DRIVER_R, inner_r=DRIVER_R - 4.0, h=5.0, bevel=0.8, center_z=True)
        pk.pbr(ring, "brass", color=ACCENT_COLOR)
        pk.place(ring, x=sx * (SPK_W * 0.24), y=-(SPK_D * 0.5 + 1.5), z=4.0 + SPK_H * 0.5, rx=90)
        cone = pk.bevel_cyl(f"woofer_dome_{{side}}", r=DRIVER_R * 0.42, h=4.0, bevel=1.5, center_z=True)
        pk.pbr(cone, "anodized_metal", color="#1b1e24")
        pk.place(cone, x=sx * (SPK_W * 0.24), y=-(SPK_D * 0.5 + 1.0), z=4.0 + SPK_H * 0.5, rx=90)
        drivers.extend([ring, cone])

    # Top control plate & brass volume knob
    ctrl_bar = pk.bevel_box("top_control_panel", w=SPK_W * 0.55, d=24.0, h=3.5, bevel=1.0)
    pk.pbr(ctrl_bar, "anodized_metal", color="#262a31")
    pk.place(ctrl_bar, z=4.0 + SPK_H - 1.0)

    vol_knob = pk.bevel_cyl("volume_knob", r=9.5, h=10.0, bevel=1.5)
    pk.pbr(vol_knob, "brass", color=ACCENT_COLOR)
    pk.place(vol_knob, x=SPK_W * 0.16, z=4.0 + SPK_H + 1.0)

    return pk.group("portable_speaker", *feet, enclosure, grille, *drivers, ctrl_bar, vol_knob)
'''
    return ArchetypeSample(
        f"p3d_speaker_{idx:03d}", "portable_bluetooth_speaker", "audio_wearable",
        "Retro-modern portable Bluetooth speaker with beveled enclosure, 4 rubber feet, front fabric grille, dual metallic woofer rings, top control strip, and brass volume knob.",
        "ลำโพงบลูทูธพกพาดีไซน์โมเดิร์นเรโทร ตัวตู้ขอบมนพร้อมขาตั้งยาง 4 ขา ตะแกรงผ้าด้านหน้า วงแหวนลำโพงคู่สีทองเหลือง แผงควบคุมด้านบน และปุ่มหมุนปรับเสียง",
        code,
    )


def gen_analog_wristwatch(rng: random.Random, idx: int) -> ArchetypeSample:
    case_r = _ri(rng, 20, 24)
    case_h = _ri(rng, 9, 12)
    case_preset, case_hex = _pick(rng, [("chrome", "#dce2e8"), ("brass", "#d4a84f"), ("anodized_metal", "#2a2e35")])
    dial_hex = _pick(rng, ["#16243b", "#f4f0e6", "#1a1c20", "#1b4332"])
    strap_hex = _pick(rng, ["#4a2c1a", "#1d1f24", "#7f4f24"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CASE_R = {case_r}
CASE_H = {case_h}
CASE_COLOR = "{case_hex}"
DIAL_COLOR = "{dial_hex}"
STRAP_COLOR = "{strap_hex}"


def build():
    # Standing wristwatch resting on curved strap loop (lying flat cleanly on Z=0)
    case_back = pk.bevel_cyl("watch_case", r=CASE_R, h=CASE_H, bevel=1.8)
    pk.pbr(case_back, "{case_preset}", color=CASE_COLOR)

    bezel = pk.rounded_ring("watch_bezel", outer_r=CASE_R, inner_r=CASE_R - 3.2, h=3.2, bevel=0.8)
    pk.pbr(bezel, "{case_preset}", color=CASE_COLOR)
    pk.place(bezel, z=CASE_H - 1.2)

    dial = pk.bevel_cyl("watch_dial", r=CASE_R - 3.0, h=1.8, bevel=0.3)
    pk.pbr(dial, "satin_plastic", color=DIAL_COLOR)
    pk.place(dial, z=CASE_H - 1.0)

    h_hand = pk.bevel_box("hour_hand", w=2.0, d=CASE_R * 0.48, h=1.0, bevel=0.2)
    pk.pbr(h_hand, "chrome", color="#eef2f6")
    pk.place(h_hand, y=CASE_R * 0.22, z=CASE_H + 0.6, rz=35)

    m_hand = pk.bevel_box("minute_hand", w=1.5, d=CASE_R * 0.70, h=1.0, bevel=0.2)
    pk.pbr(m_hand, "chrome", color="#eef2f6")
    pk.place(m_hand, y=CASE_R * 0.30, z=CASE_H + 0.9, rz=-50)

    crown = pk.bevel_cyl("watch_crown", r=3.2, h=5.0, bevel=0.8, center_z=True)
    pk.pbr(crown, "{case_preset}", color=CASE_COLOR)
    pk.place(crown, x=CASE_R + 1.5, z=CASE_H * 0.5, ry=90)

    # Upper and lower leather watch straps extending along +Y and -Y
    strap_top = pk.bevel_box("strap_upper", w=CASE_R * 0.92, d=68.0, h=4.0, bevel=1.2)
    pk.pbr(strap_top, "leather", color=STRAP_COLOR)
    pk.place(strap_top, y=CASE_R + 31.0, z=1.5)

    strap_bot = pk.bevel_box("strap_lower", w=CASE_R * 0.92, d=76.0, h=4.0, bevel=1.2)
    pk.pbr(strap_bot, "leather", color=STRAP_COLOR)
    pk.place(strap_bot, y=-(CASE_R + 35.0), z=1.5)

    buckle = pk.bevel_box("strap_buckle", w=CASE_R * 1.04, d=12.0, h=5.5, bevel=1.0)
    pk.pbr(buckle, "{case_preset}", color=CASE_COLOR)
    pk.place(buckle, y=CASE_R + 64.0, z=1.0)

    return pk.group("analog_wristwatch", case_back, bezel, dial, h_hand, m_hand, crown, strap_top, strap_bot, buckle)
'''
    return ArchetypeSample(
        f"p3d_watch_{idx:03d}", "analog_wristwatch", "audio_wearable",
        "Classic analog wristwatch with round metallic case, chamfered bezel, colored dial, hour and minute hands, side crown knob, and matching leather straps with metal buckle.",
        "นาฬิกาข้อมือเข็มอนาล็อก ตัวเรือนโลหะทรงกลม ขอบเบเซล หน้าปัดพร้อมเข็มชั่วโมง-นาที เม็ดมะยมด้านข้าง และสายหนังพร้อมหัวเข็มขัดโลหะ",
        code,
    )


def gen_studio_turntable(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 360, 420)
    d = _ri(rng, 290, 340)
    h = _ri(rng, 42, 54)
    platter_r = round(min(w, d) * 0.40, 1)
    wood_preset = _pick(rng, ["wood_walnut", "wood_oak", "matte_plastic"])
    wood_hex = "#5c3b22" if wood_preset == "wood_walnut" else ("#b88754" if wood_preset == "wood_oak" else "#202329")
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

PLINTH_W = {w}
PLINTH_D = {d}
PLINTH_H = {h}
PLATTER_R = {platter_r}
PLINTH_COLOR = "{wood_hex}"


def build():
    feet = []
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        ft = pk.bevel_cyl(f"foot_{{i}}", r=18.0, h=14.0, bevel=2.5)
        pk.pbr(ft, "matte_rubber", color="#181a1f")
        pk.place(ft, x=sx * (PLINTH_W * 0.40), y=sy * (PLINTH_D * 0.38), z=0.0)
        feet.append(ft)

    plinth = pk.bevel_box("turntable_plinth", w=PLINTH_W, d=PLINTH_D, h=PLINTH_H, bevel=4.0)
    pk.pbr(plinth, "{wood_preset}", color=PLINTH_COLOR)
    pk.place(plinth, z=12.0)

    top_z = 12.0 + PLINTH_H
    px = -PLINTH_W * 0.10
    platter = pk.bevel_cyl("aluminum_platter", r=PLATTER_R, h=14.0, bevel=1.8)
    pk.pbr(platter, "brushed_steel", color="#cfd5dc")
    pk.place(platter, x=px, y=0.0, z=top_z - 1.0)

    vinyl = pk.bevel_cyl("vinyl_record", r=PLATTER_R - 4.0, h=3.0, bevel=0.5)
    pk.pbr(vinyl, "glossy_plastic", color="#141619")
    pk.place(vinyl, x=px, y=0.0, z=top_z + 12.0)

    label = pk.bevel_cyl("record_label", r=PLATTER_R * 0.32, h=3.5, bevel=0.3)
    pk.pbr(label, "satin_plastic", color="#c94b34")
    pk.place(label, x=px, y=0.0, z=top_z + 12.2)

    spindle = pk.bevel_cyl("center_spindle", r=3.5, h=14.0, bevel=0.8)
    pk.pbr(spindle, "chrome", color="#e5eaef")
    pk.place(spindle, x=px, y=0.0, z=top_z + 14.0)

    # Tonearm assembly on right side (+X)
    tx, ty = PLINTH_W * 0.36, PLINTH_D * 0.28
    pivot = pk.bevel_cyl("tonearm_base", r=22.0, h=22.0, bevel=2.5)
    pk.pbr(pivot, "anodized_metal", color="#272b33")
    pk.place(pivot, x=tx, y=ty, z=top_z - 1.0)

    arm = pk.tube_path(
        "tonearm_tube",
        [(tx, ty, top_z + 18.0), (tx - 15.0, ty - 65.0, top_z + 20.0), (tx - 58.0, ty - 145.0, top_z + 19.0)],
        radius=3.5,
        subdiv=4,
    )
    pk.pbr(arm, "chrome", color="#dce2e8")

    headshell = pk.bevel_box("cartridge_headshell", w=18.0, d=34.0, h=11.0, bevel=1.5)
    pk.pbr(headshell, "anodized_metal", color="#1e2229")
    pk.place(headshell, x=tx - 60.0, y=ty - 152.0, z=top_z + 12.0, rz=22)

    knob = pk.bevel_cyl("speed_knob", r=12.0, h=12.0, bevel=1.5)
    pk.pbr(knob, "brass", color="#d4a84f")
    pk.place(knob, x=PLINTH_W * 0.36, y=-PLINTH_D * 0.30, z=top_z - 1.0)

    return pk.group("studio_turntable", *feet, plinth, platter, vinyl, label, spindle, pivot, arm, headshell, knob)
'''
    return ArchetypeSample(
        f"p3d_turntable_{idx:03d}", "studio_turntable", "audio_wearable",
        "Hi-fi vinyl record player turntable with plinth, 4 rubber feet, aluminum platter, black vinyl record with center label and spindle, S-curved chrome tonearm with cartridge headshell, and brass speed knob.",
        "เครื่องเล่นแผ่นเสียงไวนิลไฮไฟ ฐานไม้พร้อมขาตั้งยาง จานหมุนอลูมิเนียม แผ่นเสียงสีดำพร้อมฉลากกลางและแกนหมุน แขนเข็มโครเมียมพร้อมหัวเข็ม และปุ่มหมุนทองเหลือง",
        code,
    )


# ---------------------------------------------------------------------------
# 4. LIGHTING & FIXTURES (3 archetypes)
# ---------------------------------------------------------------------------
def gen_architect_desk_lamp(rng: random.Random, idx: int) -> ArchetypeSample:
    base_r = _ri(rng, 58, 76)
    base_h = _ri(rng, 18, 26)
    neck_h = _ri(rng, 220, 290)
    reach = round(neck_h * rng.uniform(0.36, 0.46), 1)
    shade_r = _ri(rng, 44, 58)
    shade_h = round(shade_r * rng.uniform(1.15, 1.35), 1)
    base_hex, shade_hex, metal_preset, metal_hex = _pick(rng, [
        ("#363b42", "#1b4332", "brass", "#d4a84f"),
        ("#22262c", "#1e3a5f", "brass", "#cfa349"),
        ("#e8e3d9", "#9b3b2e", "brass", "#d4a84f"),
        ("#2c3038", "#2b2f36", "chrome", "#d8dde3"),
    ])
    # Exact geometric mating: curved brass tube starts inside base collar (0, +18, base_h-2),
    # rises cleanly, arcs forward to (0, -reach, neck_h), and plugs directly into shade_cap!
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BASE_R = {base_r}
BASE_H = {base_h}
NECK_H = {neck_h}
REACH_Y = {reach}
SHADE_R = {shade_r}
SHADE_H = {shade_h}
BASE_COLOR = "{base_hex}"
SHADE_COLOR = "{shade_hex}"
METAL_COLOR = "{metal_hex}"


def build():
    # Weighted circular ceramic base resting on Z = 0
    base = pk.bevel_cyl("ceramic_base", r=BASE_R, h=BASE_H, bevel=4.0)
    pk.pbr(base, "ceramic", color=BASE_COLOR)

    # Brass push switch sitting cleanly on front of base
    switch_bezel = pk.bevel_cyl("switch_bezel", r=9.0, h=4.5, bevel=1.0)
    pk.pbr(switch_bezel, "{metal_preset}", color=METAL_COLOR)
    pk.place(switch_bezel, y=-BASE_R * 0.52, z=BASE_H - 1.0)

    switch_btn = pk.bevel_cyl("brass_switch", r=6.2, h=8.0, bevel=1.2)
    pk.pbr(switch_btn, "{metal_preset}", color=METAL_COLOR)
    pk.place(switch_btn, y=-BASE_R * 0.52, z=BASE_H + 1.0)

    # Stem collar mounted on rear half of base
    stem_y0 = BASE_R * 0.34
    collar = pk.bevel_cyl("stem_collar", r=14.0, h=14.0, bevel=2.0)
    pk.pbr(collar, "{metal_preset}", color=METAL_COLOR)
    pk.place(collar, y=stem_y0, z=BASE_H - 2.0)

    # Continuous graceful curved gooseneck arm connecting collar -> top of lampshade with ZERO gap!
    shade_top_z = NECK_H - 26.0
    neck_pts = [
        (0.0, stem_y0, BASE_H + 4.0),
        (0.0, stem_y0 + 10.0, BASE_H + NECK_H * 0.45),
        (0.0, stem_y0 - REACH_Y * 0.25, NECK_H),
        (0.0, -REACH_Y * 0.72, NECK_H + 8.0),
        (0.0, -REACH_Y, shade_top_z + 6.0),
    ]
    arm = pk.tube_path("curved_brass_arm", neck_pts, radius=6.5, segs=22, subdiv=6)
    pk.pbr(arm, "{metal_preset}", color=METAL_COLOR)

    # Brass shade socket cap connecting arm tip directly into conical lampshade
    cap = pk.bevel_cyl("shade_cap", r=15.0, h=18.0, bevel=2.5)
    pk.pbr(cap, "{metal_preset}", color=METAL_COLOR)
    pk.place(cap, y=-REACH_Y, z=shade_top_z - 6.0)

    # Hollow conical lampshade revolved around Z, hanging cleanly from cap at (0, -REACH_Y, shade_top_z)
    prof = [
        (13.0, shade_top_z),
        (SHADE_R * 0.52, shade_top_z - SHADE_H * 0.22),
        (SHADE_R, shade_top_z - SHADE_H),
        (SHADE_R - 3.0, shade_top_z - SHADE_H),
        (SHADE_R * 0.50 - 3.0, shade_top_z - SHADE_H * 0.24),
        (10.0, shade_top_z - 4.0),
    ]
    shade = pk.revolve("conical_lampshade", prof, segs=64, cap_ends=False)
    pk.pbr(shade, "satin_plastic", color=SHADE_COLOR)
    pk.place(shade, y=-REACH_Y)

    # Warm glowing emissive bulb tucked inside lampshade
    bulb = s3d.sphere("warm_bulb", d=34.0)
    pk.pbr(bulb, "emissive", color="#fff1c2", emission=4.5)
    pk.place(bulb, y=-REACH_Y, z=shade_top_z - SHADE_H * 0.72)

    return pk.group("architect_desk_lamp", base, switch_bezel, switch_btn, collar, arm, cap, shade, bulb)
'''
    return ArchetypeSample(
        f"p3d_desk_lamp_{idx:03d}", "architect_desk_lamp", "lighting",
        "Minimalist architect desk lamp with heavy round ceramic base, front brass push switch, continuous curved brass gooseneck arm meeting a socket collar, conical painted metal lampshade, and warm glowing inner bulb.",
        "โคมไฟตั้งโต๊ะสถาปนิกสไตล์มินิมอล ฐานกลมเซรามิก ก้านโลหะทองเหลืองโค้งเชื่อมต่อหัวโป๊ะโคมทรงกรวย ด้านในมีหลอดไฟสว่างอุ่น และปุ่มสวิตช์ทองเหลืองบนฐาน",
        code,
    )


def gen_mushroom_lamp(rng: random.Random, idx: int) -> ArchetypeSample:
    base_r = _ri(rng, 42, 54)
    stem_h = _ri(rng, 130, 175)
    dome_r = round(base_r * rng.uniform(1.75, 2.1), 1)
    color_hex, preset = _pick(rng, [
        ("#e8dfd1", "ceramic"),
        ("#d96b43", "glossy_plastic"),
        ("#2d5a4c", "glossy_plastic"),
        ("#f5c242", "glossy_plastic"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BASE_R = {base_r}
STEM_H = {stem_h}
DOME_R = {dome_r}
LAMP_COLOR = "{color_hex}"


def build():
    stem_prof = [
        (0.0, 0.0),
        (BASE_R, 0.0),
        (BASE_R * 0.96, 16.0),
        (BASE_R * 0.56, STEM_H * 0.42),
        (BASE_R * 0.48, STEM_H),
        (0.0, STEM_H),
    ]
    stem = pk.revolve("mushroom_stem", stem_prof, segs=64)
    pk.pbr(stem, "{preset}", color=LAMP_COLOR)

    collar = pk.bevel_cyl("brass_collar", r=BASE_R * 0.52, h=14.0, bevel=1.5)
    pk.pbr(collar, "brass", color="#d4a84f")
    pk.place(collar, z=STEM_H - 4.0)

    diffuser = pk.bevel_cyl("warm_diffuser", r=DOME_R * 0.92, h=8.0, bevel=2.0)
    pk.pbr(diffuser, "emissive", color="#fff4d2", emission=3.5)
    pk.place(diffuser, z=STEM_H + 6.0)

    shade = pk.dome("mushroom_dome", r=DOME_R, half="top", start_deg=0.0, end_deg=90.0, segs=64)
    pk.pbr(shade, "{preset}", color=LAMP_COLOR)
    pk.place(shade, z=STEM_H + 8.0)

    finial = pk.bevel_cyl("top_finial", r=9.0, h=7.0, bevel=2.0)
    pk.pbr(finial, "brass", color="#d4a84f")
    pk.place(finial, z=STEM_H + 8.0 + DOME_R - 2.0)

    return pk.group("mushroom_table_lamp", stem, collar, diffuser, shade, finial)
'''
    return ArchetypeSample(
        f"p3d_mushroom_lamp_{idx:03d}", "mushroom_table_lamp", "lighting",
        "Mid-century mushroom table lamp with flared turned stem, brass neck collar, glowing warm under-diffuser, wide smooth dome shade, and brass top finial.",
        "โคมไฟตั้งโต๊ะทรงเห็ดสไตล์เรโทร ขาตั้งกลึงทรงเว้า คอทองเหลือง แผ่นกระจายแสงอุ่นใต้โคม โป๊ะโดมครึ่งวงกลมเรียบเงา และจุกทองเหลืองด้านบน",
        code,
    )


def gen_camping_lantern(rng: random.Random, idx: int) -> ArchetypeSample:
    base_r = _ri(rng, 44, 54)
    glass_h = _ri(rng, 88, 115)
    body_hex = _pick(rng, ["#1b4332", "#9b2226", "#1d3557", "#2b2d32", "#c8754d"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BASE_R = {base_r}
GLASS_H = {glass_h}
BODY_COLOR = "{body_hex}"


def build():
    base = pk.bevel_cyl("lantern_base", r=BASE_R, h=34.0, bevel=4.0)
    pk.pbr(base, "anodized_metal", color=BODY_COLOR)

    knob = pk.bevel_cyl("dimmer_knob", r=7.5, h=8.0, bevel=1.5, center_z=True)
    pk.pbr(knob, "brass", color="#d4a84f")
    pk.place(knob, y=-BASE_R - 1.5, z=17.0, rx=90)

    glass = pk.rounded_ring("glass_globe", outer_r=BASE_R * 0.78, inner_r=BASE_R * 0.72, h=GLASS_H, bevel=0.6)
    pk.pbr(glass, "glass", color="#eef6ff")
    pk.place(glass, z=32.0)

    core = pk.bevel_cyl("warm_filament", r=9.0, h=GLASS_H * 0.58, bevel=3.0)
    pk.pbr(core, "emissive", color="#ffdf99", emission=5.5)
    pk.place(core, z=34.0 + GLASS_H * 0.16)

    top_z = 32.0 + GLASS_H
    cap = pk.revolve("lantern_hood", [(0, 0), (BASE_R * 1.05, 0), (BASE_R * 0.85, 16), (BASE_R * 0.45, 28), (0, 28)], segs=64)
    pk.pbr(cap, "anodized_metal", color=BODY_COLOR)
    pk.place(cap, z=top_z - 2.0)

    rods = []
    for i in range(4):
        ang = math.radians(45 + i * 90)
        rx_p, ry_p = (BASE_R * 0.86) * math.cos(ang), (BASE_R * 0.86) * math.sin(ang)
        rod = pk.bevel_cyl(f"guard_rod_{{i+1}}", r=2.6, h=GLASS_H + 8.0, bevel=0.4)
        pk.pbr(rod, "brass", color="#d4a84f")
        pk.place(rod, x=rx_p, y=ry_p, z=30.0)
        rods.append(rod)

    # Curved metal carry bail handle attached to hood sides
    bail_pts = []
    for deg in range(180, -1, -20):
        rad = math.radians(deg)
        bail_pts.append((BASE_R * 0.88 * math.cos(rad), 0.0, top_z + 10.0 + BASE_R * 0.92 * math.sin(rad)))
    handle = pk.tube_path("carry_handle", bail_pts, radius=3.2, subdiv=4)
    pk.pbr(handle, "chrome", color="#d8dde3")

    return pk.group("camping_lantern", base, knob, glass, core, cap, *rods, handle)
'''
    return ArchetypeSample(
        f"p3d_lantern_{idx:03d}", "camping_lantern", "lighting",
        "Vintage metal camping lantern with cylindrical fuel base, front brass dimmer knob, transparent glass chimney, warm glowing filament core, 4 brass guard rods, domed top hood, and curved wire carry handle.",
        "ตะเกียงแคมป์ปิ้งโลหะวินเทจ ฐานทรงกระบอกพร้อมปุ่มหรี่ไฟทองเหลือง หลอดแก้วใส ไส้ไฟสว่างอุ่นด้านใน ก้านกันกระแทก 4 เส้น ฝาครอบด้านบน และหูหิ้วโค้ง",
        code,
    )


# ---------------------------------------------------------------------------
# 5. DRINKWARE, KITCHEN & EVERYDAY PRODUCTS (4 archetypes)
# ---------------------------------------------------------------------------
def gen_espresso_mug_saucer(rng: random.Random, idx: int) -> ArchetypeSample:
    cup_r = _ri(rng, 34, 44)
    cup_h = _ri(rng, 68, 92)
    saucer_r = round(cup_r * rng.uniform(1.65, 1.85), 1)
    cup_hex, saucer_hex = _pick(rng, [
        ("#f4efe6", "#f4efe6"),
        ("#264653", "#ebe5db"),
        ("#9b4a34", "#f2ece2"),
        ("#2f3e46", "#cad2c5"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CUP_R = {cup_r}
CUP_H = {cup_h}
SAUCER_R = {saucer_r}
CUP_COLOR = "{cup_hex}"
SAUCER_COLOR = "{saucer_hex}"


def build():
    saucer = pk.revolve(
        "saucer_plate",
        [(0, 0), (SAUCER_R * 0.58, 0), (SAUCER_R, 12), (SAUCER_R - 3, 14), (SAUCER_R * 0.56, 6), (0, 6)],
        segs=64,
    )
    pk.pbr(saucer, "ceramic", color=SAUCER_COLOR)

    cup = pk.revolve(
        "mug_body",
        [
            (0, 6), (CUP_R * 0.78, 6), (CUP_R, 16), (CUP_R, 6 + CUP_H),
            (CUP_R - 4.5, 6 + CUP_H), (CUP_R - 4.5, 14), (0, 14),
        ],
        segs=64,
    )
    pk.pbr(cup, "ceramic", color=CUP_COLOR)

    rim = pk.torus("gold_rim", major_r=CUP_R - 2.2, minor_r=2.0, axis="z")
    pk.pbr(rim, "brass", color="#d4a84f")
    pk.place(rim, z=6 + CUP_H)

    handle = pk.tube_path(
        "mug_handle",
        [
            (CUP_R - 3.0, 0.0, 6 + CUP_H * 0.26),
            (CUP_R + 22.0, 0.0, 6 + CUP_H * 0.34),
            (CUP_R + 24.0, 0.0, 6 + CUP_H * 0.68),
            (CUP_R - 3.0, 0.0, 6 + CUP_H * 0.78),
        ],
        radius=5.2,
        subdiv=6,
    )
    pk.pbr(handle, "ceramic", color=CUP_COLOR)

    return pk.group("espresso_mug_saucer", saucer, cup, rim, handle)
'''
    return ArchetypeSample(
        f"p3d_mug_{idx:03d}", "espresso_mug_saucer", "drinkware_kitchen",
        "Glazed ceramic coffee mug with turned hollow wall, metallic gold rim, curved C-handle, resting on a matching ceramic saucer.",
        "แก้วกาแฟเซรามิกเจาะกลวง ขอบทองเหลือง หูจับโค้ง และจานรองแก้วเข้าชุดกัน",
        code,
    )


def gen_thermos_bottle(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 34, 42)
    h = _ri(rng, 180, 235)
    body_hex = _pick(rng, ["#1d3557", "#2d6a4f", "#9b2226", "#23272e", "#e07a5f"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BOTTLE_R = {r}
BODY_H = {h}
BODY_COLOR = "{body_hex}"


def build():
    # Rubber anti-slip base boot
    boot = pk.bevel_cyl("rubber_boot", r=BOTTLE_R + 1.0, h=22.0, bevel=3.0)
    pk.pbr(boot, "matte_rubber", color="#1b1d22")

    # Sculpted insulated stainless flask body
    prof = [
        (0, 18), (BOTTLE_R, 18), (BOTTLE_R, BODY_H * 0.78),
        (BOTTLE_R * 0.88, BODY_H * 0.88), (BOTTLE_R * 0.68, BODY_H), (0, BODY_H),
    ]
    body = pk.revolve("flask_body", prof, segs=64)
    pk.pbr(body, "satin_plastic", color=BODY_COLOR)

    collar = pk.bevel_cyl("steel_collar", r=BOTTLE_R * 0.69, h=14.0, bevel=1.5)
    pk.pbr(collar, "brushed_steel", color="#cfd5dc")
    pk.place(collar, z=BODY_H - 2.0)

    cap = pk.bevel_cyl("screw_cap", r=BOTTLE_R * 0.72, h=28.0, bevel=3.5)
    pk.pbr(cap, "matte_plastic", color="#1e2229")
    pk.place(cap, z=BODY_H + 10.0)

    # Hinged carry loop arcing over the screw cap
    loop_r = BOTTLE_R * 0.62
    loop_pts = []
    for deg in range(180, -1, -20):
        rad = math.radians(deg)
        loop_pts.append((loop_r * math.cos(rad), 0.0, BODY_H + 34.0 + loop_r * 0.85 * math.sin(rad)))
    loop = pk.tube_path("carry_loop", loop_pts, radius=3.5, subdiv=4)
    pk.pbr(loop, "matte_rubber", color="#22262d")

    return pk.group("thermos_bottle", boot, body, collar, cap, loop)
'''
    return ArchetypeSample(
        f"p3d_thermos_{idx:03d}", "thermos_bottle", "drinkware_kitchen",
        "Insulated stainless steel thermos water bottle with rubber anti-slip boot, tapered shoulder body, brushed steel neck collar, matte screw cap, and top carry loop.",
        "กระติกน้ำเก็บอุณหภูมิทรงกระบอก มีฐานยางกันลื่น ตัวขวดโค้งรับคอ คอขวดสเตนเลส ฝาเกลียวสีดำ และหูหิ้วโค้งด้านบน",
        code,
    )


def gen_electric_toaster(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 220, 260)
    d = _ri(rng, 140, 165)
    h = _ri(rng, 150, 175)
    body_hex = _pick(rng, ["#d8e2dc", "#e63946", "#1d3557", "#f4f1ea", "#2a2d34"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

TOASTER_W = {w}
TOASTER_D = {d}
TOASTER_H = {h}
BODY_COLOR = "{body_hex}"


def build():
    feet = []
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        ft = pk.bevel_cyl(f"foot_{{i}}", r=11.0, h=8.0, bevel=1.5)
        pk.pbr(ft, "matte_rubber", color="#181a1f")
        pk.place(ft, x=sx * (TOASTER_W * 0.36), y=sy * (TOASTER_D * 0.34), z=0.0)
        feet.append(ft)

    base_trim = pk.bevel_box("chrome_base_trim", w=TOASTER_W + 4.0, d=TOASTER_D + 4.0, h=14.0, bevel=3.0)
    pk.pbr(base_trim, "chrome", color="#dce2e8")
    pk.place(base_trim, z=6.0)

    body = pk.bevel_box("toaster_body", w=TOASTER_W, d=TOASTER_D, h=TOASTER_H - 14.0, bevel=16.0)
    pk.pbr(body, "glossy_plastic", color=BODY_COLOR)
    pk.place(body, z=16.0)

    # Dual bread slot bezels on top (+Z)
    top_z = 16.0 + TOASTER_H - 14.0
    slots = []
    for i, sy in enumerate([-TOASTER_D * 0.20, TOASTER_D * 0.20], 1):
        trim = pk.bevel_box(f"slot_trim_{{i}}", w=TOASTER_W * 0.68, d=30.0, h=5.0, bevel=2.0)
        pk.pbr(trim, "chrome", color="#dfe4ea")
        pk.place(trim, y=sy, z=top_z - 2.0)
        dark = pk.bevel_box(f"slot_inner_{{i}}", w=TOASTER_W * 0.62, d=22.0, h=4.0, bevel=1.0)
        pk.pbr(dark, "matte_plastic", color="#16181c")
        pk.place(dark, y=sy, z=top_z - 0.5)
        slots.extend([trim, dark])

    # Side lever track & chrome ball handle on +X end
    lever_bar = pk.bevel_box("lever_bar", w=18.0, d=12.0, h=10.0, bevel=2.0)
    pk.pbr(lever_bar, "chrome", color="#dce2e8")
    pk.place(lever_bar, x=TOASTER_W * 0.5 + 6.0, z=TOASTER_H * 0.62)

    lever_knob = s3d.sphere("lever_knob", d=22.0)
    pk.pbr(lever_knob, "chrome", color="#e5eaef")
    pk.place(lever_knob, x=TOASTER_W * 0.5 + 16.0, z=TOASTER_H * 0.62 - 6.0)

    # Browning dial on front (+X end lower)
    dial = pk.bevel_cyl("browning_dial", r=14.0, h=10.0, bevel=2.0, center_z=True)
    pk.pbr(dial, "chrome", color="#d8dde3")
    pk.place(dial, x=TOASTER_W * 0.5 + 3.0, z=TOASTER_H * 0.30, ry=90)

    return pk.group("retro_toaster", *feet, base_trim, body, *slots, lever_bar, lever_knob, dial)
'''
    return ArchetypeSample(
        f"p3d_toaster_{idx:03d}", "electric_toaster", "drinkware_kitchen",
        "Retro 2-slice electric toaster with glossy rounded enamel body, chrome base trim, 4 rubber feet, dual top bread slots, side lever ball handle, and browning control dial.",
        "เครื่องปิ้งขนมปังสไตล์เรโทร 2 ช่อง บอดี้ขอบมนเงางาม ขอบฐานโครเมียม ขายาง 4 ขา ช่องใส่ขนมปังคู่ด้านบน ก้านกดข้างหัวกลม และปุ่มหมุนปรับระดับความเกรียม",
        code,
    )


def gen_table_fan(rng: random.Random, idx: int) -> ArchetypeSample:
    cage_r = _ri(rng, 72, 90)
    base_r = round(cage_r * 0.68, 1)
    stand_h = round(cage_r * 1.15, 1)
    fan_hex = _pick(rng, ["#d8e2dc", "#264653", "#23272e", "#e8dfd1"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CAGE_R = {cage_r}
BASE_R = {base_r}
STAND_H = {stand_h}
FAN_COLOR = "{fan_hex}"


def build():
    base = pk.revolve("fan_base", [(0, 0), (BASE_R, 0), (BASE_R * 0.92, 16), (BASE_R * 0.45, 26), (0, 26)], segs=64)
    pk.pbr(base, "satin_plastic", color=FAN_COLOR)

    btn = pk.bevel_cyl("speed_btn", r=6.5, h=6.0, bevel=1.2)
    pk.pbr(btn, "chrome", color="#dce2e8")
    pk.place(btn, y=-BASE_R * 0.55, z=16.0)

    neck = pk.bevel_cyl("fan_neck", r=10.5, h=STAND_H, bevel=2.0)
    pk.pbr(neck, "chrome", color="#d8dde3")
    pk.place(neck, y=8.0, z=20.0)

    cz = 20.0 + STAND_H + CAGE_R * 0.25
    motor = pk.bevel_cyl("motor_housing", r=28.0, h=52.0, bevel=7.0, center_z=True)
    pk.pbr(motor, "satin_plastic", color=FAN_COLOR)
    pk.place(motor, y=16.0, z=cz, rx=90)

    # Front and rear protective wire cage rings (axis="y" faces front -Y!)
    ring_f = pk.torus("cage_ring_front", major_r=CAGE_R, minor_r=3.0, axis="y")
    ring_b = pk.torus("cage_ring_back", major_r=CAGE_R, minor_r=3.0, axis="y")
    ring_mid = pk.torus("cage_ring_inner", major_r=CAGE_R * 0.55, minor_r=2.2, axis="y")
    pk.pbr([ring_f, ring_b, ring_mid], "chrome", color="#dce2e8")
    pk.place(ring_f, y=-24.0, z=cz)
    pk.place(ring_b, y=0.0, z=cz)
    pk.place(ring_mid, y=-27.0, z=cz)

    # Radial struts connecting front/back rings & motor
    struts = []
    for i in range(4):
        ang = math.radians(i * 90)
        sx, sz = CAGE_R * math.cos(ang), CAGE_R * math.sin(ang)
        st = pk.tube_path(
            f"cage_strut_{{i+1}}",
            [(0.0, 2.0, cz), (sx, 0.0, cz + sz), (sx, -24.0, cz + sz), (0.0, -28.0, cz)],
            radius=2.2,
            subdiv=3,
        )
        pk.pbr(st, "chrome", color="#dce2e8")
        struts.append(st)

    # Central spinner hub & 4 fan blades inside cage
    hub = pk.bevel_cyl("blade_hub", r=14.0, h=16.0, bevel=3.0, center_z=True)
    pk.pbr(hub, "anodized_metal", color="#2c313a")
    pk.place(hub, y=-12.0, z=cz, rx=90)

    blades = []
    for i in range(4):
        ang = i * 90
        bl = pk.bevel_box(f"fan_blade_{{i+1}}", w=24.0, d=3.5, h=CAGE_R * 0.72, bevel=1.2)
        pk.pbr(bl, "brushed_steel", color="#c8ced6")
        pk.place(bl, y=-12.0, z=cz, ry=ang, rz=18)
        blades.append(bl)

    return pk.group("retro_table_fan", base, btn, neck, motor, ring_f, ring_b, ring_mid, *struts, hub, *blades)
'''
    return ArchetypeSample(
        f"p3d_fan_{idx:03d}", "table_fan", "drinkware_kitchen",
        "Retro metal desktop table fan with weighted round base, chrome neck stand, rear motor housing, circular wire safety cage rings, central hub, and 4 angled blades.",
        "พัดลมตั้งโต๊ะสไตล์เรโทร ฐานกลม ก้านเสาโครเมียม ตัวมอเตอร์ด้านหลัง ตะแกรงป้องกันทรงกลม และใบพัด 4 แฉกพร้อมดุมกลาง",
        code,
    )


# ---------------------------------------------------------------------------
# 6. TOOLS, HARDWARE & MECHANICAL (3 archetypes)
# ---------------------------------------------------------------------------
def gen_claw_hammer(rng: random.Random, idx: int) -> ArchetypeSample:
    handle_l = _ri(rng, 250, 310)
    head_l = round(handle_l * 0.42, 1)
    handle_preset, handle_hex = _pick(rng, [("wood_oak", "#b88754"), ("wood_walnut", "#6e472b"), ("matte_rubber", "#22262d")])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

HANDLE_L = {handle_l}
HEAD_L = {head_l}
HANDLE_COLOR = "{handle_hex}"
STEEL_COLOR = "#5b626b"


def build():
    # Ergonomic handle standing upright along +Z, resting at Z=0
    handle_prof = [
        (0, 0), (14, 0), (17, 35), (15, 110), (13, HANDLE_L - 40), (14, HANDLE_L), (0, HANDLE_L),
    ]
    handle = pk.revolve("hammer_handle", handle_prof, segs=40)
    pk.pbr(handle, "{handle_preset}", color=HANDLE_COLOR)

    grip = pk.revolve("rubber_grip", [(14.5, 4), (17.8, 36), (16.0, 105), (14.5, 105)], segs=40, cap_ends=False)
    pk.pbr(grip, "matte_rubber", color="#1b1e23")

    hz = HANDLE_L - 12.0
    collar = pk.bevel_box("head_eye", w=32.0, d=36.0, h=30.0, bevel=4.0, center_z=True)
    pk.pbr(collar, "brushed_steel", color=STEEL_COLOR)
    pk.place(collar, z=hz)

    # Neck and circular striking face pointing FRONT (-Y)
    neck = pk.bevel_cyl("striking_neck", r=11.0, h=HEAD_L * 0.28, bevel=1.5, center_z=True)
    pk.pbr(neck, "brushed_steel", color=STEEL_COLOR)
    pk.place(neck, y=-(18.0 + HEAD_L * 0.12), z=hz, rx=90)

    face = pk.bevel_cyl("striking_face", r=15.0, h=14.0, bevel=2.0, center_z=True)
    pk.pbr(face, "chrome", color="#b8c0c8")
    pk.place(face, y=-(18.0 + HEAD_L * 0.28), z=hz, rx=90)

    # Curved split twin claw arcing backward (+Y) and downward (-Z)
    claws = []
    for side, sx in (("left", -6.5), ("right", 6.5)):
        claw = pk.tube_path(
            f"claw_{{side}}",
            [(sx, 14.0, hz + 6.0), (sx, 36.0, hz + 2.0), (sx, 54.0, hz - 12.0), (sx, 62.0, hz - 26.0)],
            radius=4.8,
            subdiv=5,
        )
        pk.pbr(claw, "brushed_steel", color=STEEL_COLOR)
        claws.append(claw)

    return pk.group("claw_hammer", handle, grip, collar, neck, face, *claws)
'''
    return ArchetypeSample(
        f"p3d_hammer_{idx:03d}", "claw_hammer", "tools_hardware",
        "Heavy-duty carpenter claw hammer with contoured handle, rubber grip sleeve, forged steel eye block, cylindrical striking neck and face, and twin curved rear nail-pulling claws.",
        "ค้อนหงอนช่างไม้ 3D แยกชิ้นส่วน ด้ามจับกลึงพร้อมปลอกยางกันลื่น หัวค้อนเหล็กหล่อ หน้าตอกทรงกระบอกด้านหน้า และหงอนถอนตะปูโค้งคู่ด้านหลัง",
        code,
    )


def gen_hand_dumbbell(rng: random.Random, idx: int) -> ArchetypeSample:
    bar_l = _ri(rng, 250, 310)
    plate_r = _ri(rng, 48, 66)
    plate_t = _ri(rng, 22, 30)
    plate_hex = _pick(rng, ["#1d2026", "#2c313a", "#1e3a5f", "#7f1d1d"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BAR_L = {bar_l}
PLATE_R = {plate_r}
PLATE_T = {plate_t}
PLATE_COLOR = "{plate_hex}"


def build():
    # Resting horizontally along X axis at Z = PLATE_R so weights sit squarely on floor Z = 0!
    bar = pk.bevel_cyl("chrome_bar", r=14.0, h=BAR_L, bevel=1.5, center_z=True)
    pk.pbr(bar, "chrome", color="#d8dde3")
    pk.place(bar, z=PLATE_R, ry=90)

    grip = pk.bevel_cyl("knurled_grip", r=15.2, h=BAR_L * 0.44, bevel=1.0, center_z=True)
    pk.pbr(grip, "brushed_steel", color="#aeb6bf")
    pk.place(grip, z=PLATE_R, ry=90)

    parts = [bar, grip]
    for side, sx in (("left", -1.0), ("right", 1.0)):
        c_in = pk.bevel_cyl(f"collar_in_{{side}}", r=20.0, h=12.0, bevel=2.0, center_z=True)
        pk.pbr(c_in, "chrome", color="#cfd5dc")
        pk.place(c_in, x=sx * (BAR_L * 0.25), z=PLATE_R, ry=90)

        p1 = pk.bevel_cyl(f"weight_inner_{{side}}", r=PLATE_R, h=PLATE_T, bevel=4.5, center_z=True)
        pk.pbr(p1, "matte_rubber", color=PLATE_COLOR)
        pk.place(p1, x=sx * (BAR_L * 0.25 + 6.0 + PLATE_T * 0.5), z=PLATE_R, ry=90)

        p2 = pk.bevel_cyl(f"weight_outer_{{side}}", r=PLATE_R * 0.86, h=PLATE_T * 0.82, bevel=4.0, center_z=True)
        pk.pbr(p2, "matte_rubber", color=PLATE_COLOR)
        pk.place(p2, x=sx * (BAR_L * 0.25 + 6.0 + PLATE_T * 1.4), z=PLATE_R, ry=90)

        c_out = pk.bevel_cyl(f"lock_nut_{{side}}", r=18.5, h=12.0, bevel=2.0, center_z=True)
        pk.pbr(c_out, "chrome", color="#d8dde3")
        pk.place(c_out, x=sx * (BAR_L * 0.25 + 6.0 + PLATE_T * 1.95), z=PLATE_R, ry=90)
        parts.extend([c_in, p1, p2, c_out])

    return pk.group("gym_dumbbell", *parts)
'''
    return ArchetypeSample(
        f"p3d_dumbbell_{idx:03d}", "hand_dumbbell", "tools_hardware",
        "Gym hand dumbbell with knurled chrome steel handle bar, inner collars, dual beveled rubber weight plates on each end, and outer chrome lock nuts.",
        "ดัมเบลออกกำลังกาย 3D แยกชิ้นส่วน แกนเหล็กโครเมียมลายกันลื่น แหวนล็อกด้านใน แผ่นน้ำหนักยางหุ้มขอบมนคู่ 2 ข้าง และน็อตล็อกปลายแกน",
        code,
    )


def gen_mechanical_valve(rng: random.Random, idx: int) -> ArchetypeSample:
    pipe_r = _ri(rng, 22, 30)
    body_l = _ri(rng, 130, 165)
    wheel_r = _ri(rng, 42, 56)
    wheel_hex = _pick(rng, ["#dc2626", "#1d4ed8", "#eab308", "#15803d"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

PIPE_R = {pipe_r}
BODY_L = {body_l}
WHEEL_R = {wheel_r}
WHEEL_COLOR = "{wheel_hex}"


def build():
    flange_r = PIPE_R * 1.65
    cz = flange_r

    main_pipe = pk.bevel_cyl("valve_pipe", r=PIPE_R, h=BODY_L, bevel=2.0, center_z=True)
    pk.pbr(main_pipe, "brass", color="#c99c42")
    pk.place(main_pipe, z=cz, ry=90)

    flange_l = pk.bevel_cyl("flange_left", r=flange_r, h=14.0, bevel=2.0, center_z=True)
    flange_r_obj = pk.bevel_cyl("flange_right", r=flange_r, h=14.0, bevel=2.0, center_z=True)
    pk.pbr([flange_l, flange_r_obj], "brass", color="#c99c42")
    pk.place(flange_l, x=-BODY_L * 0.5 + 5.0, z=cz, ry=90)
    pk.place(flange_r_obj, x=BODY_L * 0.5 - 5.0, z=cz, ry=90)

    chamber = s3d.sphere("valve_chamber", d=PIPE_R * 2.55)
    pk.pbr(chamber, "brass", color="#c99c42")
    pk.place(chamber, z=cz - PIPE_R * 1.275)

    bonnet = pk.bevel_cyl("valve_bonnet", r=PIPE_R * 0.82, h=44.0, bevel=3.0)
    pk.pbr(bonnet, "brass", color="#b88d3a")
    pk.place(bonnet, z=cz + PIPE_R * 0.8)

    stem = pk.bevel_cyl("valve_stem", r=7.5, h=42.0, bevel=1.0)
    pk.pbr(stem, "brushed_steel", color="#c8ced6")
    pk.place(stem, z=cz + PIPE_R * 0.8 + 38.0)

    wz = cz + PIPE_R * 0.8 + 78.0
    wheel_hub = pk.bevel_cyl("wheel_hub", r=12.0, h=14.0, bevel=2.0, center_z=True)
    pk.pbr(wheel_hub, "glossy_plastic", color=WHEEL_COLOR)
    pk.place(wheel_hub, z=wz)

    wheel_rim = pk.torus("handwheel_rim", major_r=WHEEL_R, minor_r=6.0, axis="z")
    pk.pbr(wheel_rim, "glossy_plastic", color=WHEEL_COLOR)
    pk.place(wheel_rim, z=wz)

    spokes = []
    for i in range(4):
        ang = i * 45
        sp = pk.bevel_box(f"wheel_spoke_{{i+1}}", w=WHEEL_R * 2.0, d=7.0, h=7.0, bevel=1.5, center_z=True)
        pk.pbr(sp, "glossy_plastic", color=WHEEL_COLOR)
        pk.place(sp, z=wz, rz=ang)
        spokes.append(sp)

    return pk.group("industrial_gate_valve", main_pipe, flange_l, flange_r_obj, chamber, bonnet, stem, wheel_hub, wheel_rim, *spokes)
'''
    return ArchetypeSample(
        f"p3d_valve_{idx:03d}", "mechanical_valve", "tools_hardware",
        "Industrial brass flanged gate valve with horizontal pipe body, bolted end flanges, spherical center chamber, vertical bonnet, steel stem, and spoked circular handwheel.",
        "วาล์วประตูน้ำทองเหลืองอุตสาหกรรม ท่อหลักพร้อมหน้าแปลน 2 ข้าง เสื้อวาล์วทรงกลม ฝาครอบแกนวาล์ว ก้านเหล็ก และพวงมาลัยหมุนแบบมีก้านซี่ล้อ",
        code,
    )


# ---------------------------------------------------------------------------
# 7. FURNITURE, VEHICLES & COMPUTING (3 archetypes)
# ---------------------------------------------------------------------------
def gen_midcentury_armchair(rng: random.Random, idx: int) -> ArchetypeSample:
    seat_w = _ri(rng, 560, 650)
    seat_d = _ri(rng, 540, 620)
    seat_h = _ri(rng, 410, 460)
    back_h = _ri(rng, 380, 440)
    fabric_hex = _pick(rng, ["#2d5a4c", "#c8754d", "#3d5a80", "#d4a373", "#5a5e66"])
    wood_preset = _pick(rng, ["wood_walnut", "wood_oak"])
    wood_hex = "#5c3b22" if wood_preset == "wood_walnut" else "#b88754"
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

SEAT_W = {seat_w}
SEAT_D = {seat_d}
SEAT_H = {seat_h}
BACK_H = {back_h}
FABRIC_COLOR = "{fabric_hex}"
WOOD_COLOR = "{wood_hex}"


def build():
    # 4 splayed wooden legs rising from Z=0 to seat frame
    leg_top_z = SEAT_H - 95.0
    lx, ly = SEAT_W * 0.42, SEAT_D * 0.40
    legs = []
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        leg = pk.tube_path(
            f"chair_leg_{{i}}",
            [(sx * (lx + 22.0), sy * (ly + 18.0), 0.0), (sx * lx, sy * ly, leg_top_z + 18.0)],
            radius=18.0,
            subdiv=2,
        )
        pk.pbr(leg, "{wood_preset}", color=WOOD_COLOR)
        legs.append(leg)

    frame = pk.bevel_box("wood_base_frame", w=SEAT_W, d=SEAT_D, h=42.0, bevel=6.0)
    pk.pbr(frame, "{wood_preset}", color=WOOD_COLOR)
    pk.place(frame, z=leg_top_z)

    seat = pk.bevel_box("seat_cushion", w=SEAT_W - 24.0, d=SEAT_D - 20.0, h=110.0, bevel=24.0)
    pk.pbr(seat, "fabric", color=FABRIC_COLOR)
    pk.place(seat, y=-6.0, z=leg_top_z + 32.0)

    back = pk.bevel_box("back_cushion", w=SEAT_W - 28.0, d=120.0, h=BACK_H, bevel=26.0)
    pk.pbr(back, "fabric", color=FABRIC_COLOR)
    pk.place(back, y=SEAT_D * 0.5 - 70.0, z=leg_top_z + 115.0, rx=-10)

    # Curved wooden armrests connecting front & rear of base frame
    arms = []
    arm_z = SEAT_H + 175.0
    for side, sx in (("left", -1.0), ("right", 1.0)):
        ax = sx * (SEAT_W * 0.5 + 8.0)
        arm = pk.tube_path(
            f"armrest_{{side}}",
            [(ax, -ly, leg_top_z + 15.0), (ax, -ly, arm_z), (ax, ly, arm_z), (ax, ly, leg_top_z + 15.0)],
            radius=20.0,
            subdiv=4,
        )
        pk.pbr(arm, "{wood_preset}", color=WOOD_COLOR)
        arms.append(arm)

    return pk.group("midcentury_armchair", *legs, frame, seat, back, *arms)
'''
    return ArchetypeSample(
        f"p3d_armchair_{idx:03d}", "midcentury_armchair", "furniture_vehicle",
        "Mid-century modern accent armchair with 4 splayed tapered wooden legs, wooden base frame, plush upholstered seat and angled backrest cushions, and wrap-around wooden armrests.",
        "เก้าอี้อาร์มแชร์สไตล์มิดเซนจูรี่ ขาไม้เฉียง 4 ขา โครงฐานไม้ เบาะนั่งและพนักพิงบุผ้านุ่ม และที่วางแขนไม้โค้งซ้ายขวา",
        code,
    )


def gen_toy_race_car(rng: random.Random, idx: int) -> ArchetypeSample:
    car_l = _ri(rng, 190, 240)
    car_w = round(car_l * 0.44, 1)
    wheel_r = round(car_l * 0.13, 1)
    body_hex, stripe_hex = _pick(rng, [
        ("#dc2626", "#fafafa"),
        ("#2563eb", "#facc15"),
        ("#15803d", "#f5f5f3"),
        ("#f97316", "#181a1f"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CAR_L = {car_l}
CAR_W = {car_w}
WHEEL_R = {wheel_r}
BODY_COLOR = "{body_hex}"
STRIPE_COLOR = "{stripe_hex}"


def build():
    # Chassis sits at Z = WHEEL_R * 0.65 so 4 tires rest squarely on Z = 0!
    base_z = WHEEL_R * 0.55
    chassis = pk.bevel_box("car_chassis", w=CAR_W, d=CAR_L * 0.78, h=30.0, bevel=7.0)
    pk.pbr(chassis, "glossy_plastic", color=BODY_COLOR)
    pk.place(chassis, y=CAR_L * 0.04, z=base_z)

    nose = pk.bevel_box("front_nosecone", w=CAR_W * 0.68, d=CAR_L * 0.32, h=20.0, bevel=6.0)
    pk.pbr(nose, "glossy_plastic", color=BODY_COLOR)
    pk.place(nose, y=-CAR_L * 0.36, z=base_z + 2.0)

    front_wing = pk.bevel_box("front_wing", w=CAR_W * 1.18, d=22.0, h=6.0, bevel=2.0)
    pk.pbr(front_wing, "satin_plastic", color=STRIPE_COLOR)
    pk.place(front_wing, y=-CAR_L * 0.47, z=base_z)

    cockpit = pk.dome("cockpit_canopy", r=CAR_W * 0.38, half="top", start_deg=0.0, end_deg=90.0, segs=48)
    pk.pbr(cockpit, "tinted_glass", color="#1b263b")
    pk.place(cockpit, y=CAR_L * 0.06, z=base_z + 26.0)

    # Rear wing pillars & spoiler blade
    py_r = CAR_L * 0.38
    p_l = pk.bevel_box("wing_strut_left", w=5.0, d=14.0, h=34.0, bevel=1.0)
    p_r = pk.bevel_box("wing_strut_right", w=5.0, d=14.0, h=34.0, bevel=1.0)
    pk.pbr([p_l, p_r], "anodized_metal", color="#22252b")
    pk.place(p_l, x=-CAR_W * 0.28, y=py_r, z=base_z + 24.0)
    pk.place(p_r, x=CAR_W * 0.28, y=py_r, z=base_z + 24.0)

    spoiler = pk.bevel_box("rear_spoiler", w=CAR_W * 1.16, d=24.0, h=7.0, bevel=2.0)
    pk.pbr(spoiler, "satin_plastic", color=STRIPE_COLOR)
    pk.place(spoiler, y=py_r + 2.0, z=base_z + 55.0)

    # Front & rear axles + 4 rubber tires with chrome rims
    wheels = []
    for a_name, ay in (("front", -CAR_L * 0.28), ("rear", CAR_L * 0.28)):
        axle = pk.bevel_cyl(f"axle_{{a_name}}", r=4.5, h=CAR_W + 26.0, bevel=0.5, center_z=True)
        pk.pbr(axle, "brushed_steel", color="#aeb6bf")
        pk.place(axle, y=ay, z=WHEEL_R, ry=90)
        wheels.append(axle)
        for s_name, sx in (("l", -1.0), ("r", 1.0)):
            wx = sx * (CAR_W * 0.5 + 12.0)
            tire = pk.bevel_cyl(f"tire_{{a_name}}_{{s_name}}", r=WHEEL_R, h=18.0, bevel=4.5, center_z=True)
            pk.pbr(tire, "matte_rubber", color="#181a1f")
            pk.place(tire, x=wx, y=ay, z=WHEEL_R, ry=90)
            rim = pk.bevel_cyl(f"rim_{{a_name}}_{{s_name}}", r=WHEEL_R * 0.58, h=19.5, bevel=1.5, center_z=True)
            pk.pbr(rim, "chrome", color="#dce2e8")
            pk.place(rim, x=wx, y=ay, z=WHEEL_R, ry=90)
            wheels.extend([tire, rim])

    return pk.group("toy_race_car", chassis, nose, front_wing, cockpit, p_l, p_r, spoiler, *wheels)
'''
    return ArchetypeSample(
        f"p3d_racecar_{idx:03d}", "toy_race_car", "furniture_vehicle",
        "Stylized Formula-style race car with glossy beveled chassis, tapered nosecone, front wing, tinted dome cockpit canopy, rear spoiler on twin struts, axles, and 4 rubber tires with chrome rims.",
        "รถแข่งฟอร์มูล่า 3D แยกชิ้นส่วน ตัวถังเงา จมูกรถเรียว ปีกหน้า กระจกห้องคนขับทรงโดม สปอยเลอร์หลังพร้อมเสาค้ำ เพลาล้อ และล้อยาง 4 ล้อพร้อมแม็กโครเมียม",
        code,
    )


def gen_desk_monitor(rng: random.Random, idx: int) -> ArchetypeSample:
    scr_w = _ri(rng, 520, 620)
    scr_h = round(scr_w * 0.58, 1)
    stand_h = round(scr_h * 0.42, 1)
    frame_preset, frame_hex = _pick(rng, [("brushed_steel", "#cfd5dc"), ("anodized_metal", "#252930")])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

SCR_W = {scr_w}
SCR_H = {scr_h}
STAND_H = {stand_h}
FRAME_COLOR = "{frame_hex}"


def build():
    base = pk.bevel_box("monitor_base", w=SCR_W * 0.38, d=180.0, h=10.0, bevel=3.0)
    pk.pbr(base, "{frame_preset}", color=FRAME_COLOR)

    neck = pk.bevel_box("stand_arm", w=54.0, d=18.0, h=STAND_H + SCR_H * 0.52, bevel=3.0)
    pk.pbr(neck, "{frame_preset}", color=FRAME_COLOR)
    pk.place(neck, y=42.0, z=8.0, rx=8)

    hinge = pk.bevel_box("vesa_hinge", w=84.0, d=38.0, h=54.0, bevel=4.0, center_z=True)
    pk.pbr(hinge, "anodized_metal", color="#262a31")
    scr_center_z = STAND_H + SCR_H * 0.5
    pk.place(hinge, y=14.0, z=scr_center_z)

    chassis = pk.bevel_box("screen_chassis", w=SCR_W, d=18.0, h=SCR_H, bevel=4.0, center_z=True)
    pk.pbr(chassis, "{frame_preset}", color=FRAME_COLOR)
    pk.place(chassis, y=-6.0, z=scr_center_z)

    chin = pk.bevel_box("screen_chin", w=SCR_W - 6.0, d=4.0, h=22.0, bevel=1.0, center_z=True)
    pk.pbr(chin, "{frame_preset}", color=FRAME_COLOR)
    pk.place(chin, y=-14.5, z=STAND_H + 12.0)

    panel = pk.bevel_box("display_glass", w=SCR_W - 14.0, d=3.0, h=SCR_H - 28.0, bevel=1.0, center_z=True)
    pk.pbr(panel, "glossy_plastic", color="#12161f")
    pk.place(panel, y=-14.8, z=scr_center_z + 8.0)

    return pk.group("studio_monitor", base, neck, hinge, chassis, chin, panel)
'''
    return ArchetypeSample(
        f"p3d_monitor_{idx:03d}", "modern_desk_monitor", "furniture_vehicle",
        "Minimalist aluminum desktop display monitor with thin rectangular base, angled stand column, rear VESA hinge, slim chassis, lower bezel chin, and glossy dark glass display panel.",
        "จอมอนิเตอร์คอมพิวเตอร์อะลูมิเนียมสไตล์มินิมอล ฐานสี่เหลี่ยมบาง ขาตั้งเอียง จุดยึดด้านหลัง บอดี้จอบาง ขอบจอล่าง และหน้าจอกระจกสีดำเงา",
        code,
    )


# Extra 4 compact high-craft training archetypes (bringing total to 24 archetypes!)
def gen_mechanical_keyboard(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 300, 340)
    d = _ri(rng, 115, 132)
    case_hex, key_hex, accent_hex = _pick(rng, [
        ("#22262d", "#e8e4dc", "#dc2626"),
        ("#cfd5dc", "#f4f2ee", "#2563eb"),
        ("#1f2937", "#374151", "#f59e0b"),
    ])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

KB_W = {w}
KB_D = {d}
CASE_COLOR = "{case_hex}"
KEY_COLOR = "{key_hex}"
ACCENT_COLOR = "{accent_hex}"


def build():
    case = pk.bevel_box("keyboard_case", w=KB_W, d=KB_D, h=18.0, bevel=4.0)
    pk.pbr(case, "anodized_metal", color=CASE_COLOR)

    plate = pk.bevel_box("switch_plate", w=KB_W - 14.0, d=KB_D - 14.0, h=3.0, bevel=0.8)
    pk.pbr(plate, "brass", color="#c9a048")
    pk.place(plate, z=16.5)

    keys = []
    rows, cols = 5, 13
    kw = (KB_W - 26.0) / cols
    kd = (KB_D - 24.0) / rows
    for r in range(rows):
        for c in range(cols):
            if r == 0 and 4 <= c <= 8:
                continue
            kx = -(KB_W - 26.0) * 0.5 + (c + 0.5) * kw
            ky = -(KB_D - 24.0) * 0.5 + (r + 0.5) * kd
            k = pk.bevel_box(f"key_{{r}}_{{c}}", w=kw - 3.0, d=kd - 3.0, h=8.5, bevel=1.5)
            is_acc = (r == rows - 1 and c == 0) or (r == 2 and c == cols - 1)
            pk.pbr(k, "satin_plastic", color=ACCENT_COLOR if is_acc else KEY_COLOR)
            pk.place(k, x=kx, y=ky, z=18.5)
            keys.append(k)

    space = pk.bevel_box("spacebar", w=kw * 5.0 - 3.0, d=kd - 3.0, h=8.5, bevel=1.5)
    pk.pbr(space, "satin_plastic", color=ACCENT_COLOR)
    pk.place(space, x=0.0, y=-(KB_D - 24.0) * 0.5 + 0.5 * kd, z=18.5)

    knob = pk.bevel_cyl("rotary_knob", r=9.0, h=12.0, bevel=1.5)
    pk.pbr(knob, "brass", color="#d4a84f")
    pk.place(knob, x=KB_W * 0.43, y=KB_D * 0.36, z=17.5)

    return pk.group("mechanical_keyboard", case, plate, *keys, space, knob)
'''
    return ArchetypeSample(
        f"p3d_keyboard_{idx:03d}", "mechanical_keyboard", "electronics_everyday",
        "Compact 65% mechanical keyboard with beveled aluminum case, brass switch plate, gridded beveled keycaps, accent Esc/Enter/Spacebar keys, and top-right rotary volume knob.",
        "คีย์บอร์ดเมคานิคอล 65% เคสอลูมิเนียมขอบมน แผ่นรองทองเหลือง ปุ่มคีย์แคปเรียงแถวพร้อมปุ่มสีเน้น Esc/Enter/Spacebar และปุ่มหมุนปรับเสียงมุมขวาบน",
        code,
    )


def gen_desk_clock(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 44, 56)
    body_hex, metal_hex = _pick(rng, [("#1b4332", "#d4a84f"), ("#9b2226", "#dce2e8"), ("#22262d", "#d4a84f")])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CLOCK_R = {r}
BODY_COLOR = "{body_hex}"
METAL_COLOR = "{metal_hex}"


def build():
    cz = CLOCK_R + 14.0
    # Two splayed brass feet at bottom
    foot_l = pk.bevel_cyl("foot_left", r=6.5, h=22.0, bevel=2.0)
    foot_r = pk.bevel_cyl("foot_right", r=6.5, h=22.0, bevel=2.0)
    pk.pbr([foot_l, foot_r], "brass", color=METAL_COLOR)
    pk.place(foot_l, x=-CLOCK_R * 0.48, z=0.0, ry=-24)
    pk.place(foot_r, x=CLOCK_R * 0.48, z=0.0, ry=24)

    body = pk.bevel_cyl("clock_body", r=CLOCK_R, h=38.0, bevel=4.5, center_z=True)
    pk.pbr(body, "glossy_plastic", color=BODY_COLOR)
    pk.place(body, z=cz, rx=90)

    bezel = pk.rounded_ring("front_bezel", outer_r=CLOCK_R, inner_r=CLOCK_R - 6.0, h=8.0, bevel=1.5, center_z=True)
    pk.pbr(bezel, "brass", color=METAL_COLOR)
    pk.place(bezel, y=-18.0, z=cz, rx=90)

    face = pk.bevel_cyl("clock_face", r=CLOCK_R - 5.5, h=3.0, bevel=0.5, center_z=True)
    pk.pbr(face, "satin_plastic", color="#f8f5ee")
    pk.place(face, y=-18.8, z=cz, rx=90)

    h_hand = pk.bevel_box("hour_hand", w=3.2, d=2.0, h=CLOCK_R * 0.46, bevel=0.4)
    m_hand = pk.bevel_box("minute_hand", w=2.4, d=2.0, h=CLOCK_R * 0.68, bevel=0.4)
    pk.pbr([h_hand, m_hand], "matte_plastic", color="#181a1f")
    pk.place(h_hand, y=-21.0, z=cz, ry=42)
    pk.place(m_hand, y=-21.6, z=cz, ry=-35)

    # Twin top alarm bells & hammer
    bells = []
    for side, sx in (("left", -1.0), ("right", 1.0)):
        stem = pk.bevel_cyl(f"bell_stem_{{side}}", r=3.5, h=18.0, bevel=0.6)
        pk.pbr(stem, "brass", color=METAL_COLOR)
        pk.place(stem, x=sx * CLOCK_R * 0.56, z=cz + CLOCK_R * 0.72, ry=sx * 32)
        bell = pk.dome(f"alarm_bell_{{side}}", r=CLOCK_R * 0.36, half="top", segs=48)
        pk.pbr(bell, "brass", color=METAL_COLOR)
        pk.place(bell, x=sx * CLOCK_R * 0.66, z=cz + CLOCK_R * 0.88, ry=sx * 32)
        bells.extend([stem, bell])

    hammer_stem = pk.bevel_cyl("hammer_stem", r=2.5, h=20.0, bevel=0.5)
    hammer_ball = s3d.sphere("hammer_ball", d=9.0)
    pk.pbr([hammer_stem, hammer_ball], "chrome", color="#dce2e8")
    pk.place(hammer_stem, z=cz + CLOCK_R - 2.0)
    pk.place(hammer_ball, z=cz + CLOCK_R + 14.0)

    return pk.group("twin_bell_clock", foot_l, foot_r, body, bezel, face, h_hand, m_hand, *bells, hammer_stem, hammer_ball)
'''
    return ArchetypeSample(
        f"p3d_clock_{idx:03d}", "twin_bell_clock", "electronics_everyday",
        "Classic twin-bell alarm clock with round painted case, front brass bezel, cream face with hour and minute hands, 2 splayed feet, twin domed brass bells on top, and center hammer striker.",
        "นาฬิกาปลุกกระดิ่งคู่เรโทร ตัวเรือนทรงกลม ขอบหน้าปัดทองเหลือง หน้าปัดสีครีมพร้อมเข็มนาฬิกา ขาตั้ง 2 ข้าง กระดิ่งทองเหลืองคู่ด้านบน และค้อนตีกระดิ่งตรงกลาง",
        code,
    )


def gen_watering_can(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 58, 74)
    h = _ri(rng, 130, 165)
    can_hex = _pick(rng, ["#2d6a4f", "#c8754d", "#1d3557", "#d4a84f", "#52796f"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CAN_R = {r}
CAN_H = {h}
CAN_COLOR = "{can_hex}"


def build():
    body = pk.revolve(
        "can_body",
        [(0, 0), (CAN_R, 0), (CAN_R * 0.92, CAN_H), (CAN_R * 0.84, CAN_H), (CAN_R * 0.88, 12), (0, 12)],
        segs=64,
    )
    pk.pbr(body, "satin_plastic", color=CAN_COLOR)

    rim = pk.torus("top_rim", major_r=CAN_R * 0.88, minor_r=3.0, axis="z")
    pk.pbr(rim, "brass", color="#d4a84f")
    pk.place(rim, z=CAN_H)

    # Long angled spout rising from lower front (-Y) up and forward
    spout = pk.tube_path(
        "watering_spout",
        [(0.0, -CAN_R * 0.82, 26.0), (0.0, -CAN_R * 1.45, CAN_H * 0.56), (0.0, -CAN_R * 2.15, CAN_H * 1.05)],
        radius=9.0,
        subdiv=4,
    )
    pk.pbr(spout, "satin_plastic", color=CAN_COLOR)

    rose = pk.revolve("spout_rose", [(7, 0), (22, 18), (0, 18)], segs=40)
    pk.pbr(rose, "brass", color="#d4a84f")
    pk.place(rose, y=-CAN_R * 2.18, z=CAN_H * 1.04, rx=52)

    # Curved wrap handle from rear (+Y) arching over the top
    handle = pk.tube_path(
        "can_handle",
        [
            (0.0, CAN_R * 0.88, 28.0),
            (0.0, CAN_R * 1.45, CAN_H * 0.62),
            (0.0, CAN_R * 1.15, CAN_H * 1.25),
            (0.0, 0.0, CAN_H * 1.32),
            (0.0, -CAN_R * 0.72, CAN_H - 2.0),
        ],
        radius=6.5,
        subdiv=6,
    )
    pk.pbr(handle, "satin_plastic", color=CAN_COLOR)

    return pk.group("watering_can", body, rim, spout, rose, handle)
'''
    return ArchetypeSample(
        f"p3d_watercan_{idx:03d}", "watering_can", "drinkware_kitchen",
        "Garden watering can with tapered cylindrical metal vessel, brass rim, long angled front spout with brass sprinkler rose head, and curved rear-to-top carry handle.",
        "บัวรดน้ำต้นไม้โลหะ ตัวถังทรงกระบอกสอบพร้อมขอบทองเหลือง พวยก้านยาวด้านหน้าพร้อมหัวฝักบัวทองเหลือง และหูจับโค้งยาวด้านหลังถึงด้านบน",
        code,
    )


def gen_chess_pawn_set(rng: random.Random, idx: int) -> ArchetypeSample:
    r = _ri(rng, 22, 30)
    h = round(r * rng.uniform(3.2, 3.8), 1)
    piece_preset, piece_hex = _pick(rng, [("wood_walnut", "#4a2e1b"), ("wood_oak", "#d8b88a"), ("ceramic", "#f5f1e8"), ("anodized_metal", "#252930")])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BASE_R = {r}
TOTAL_H = {h}
PIECE_COLOR = "{piece_hex}"


def build():
    prof = [
        (0.0, 0.0),
        (BASE_R, 0.0),
        (BASE_R, 8.0),
        (BASE_R * 0.82, 16.0),
        (BASE_R * 0.88, 22.0),
        (BASE_R * 0.64, 30.0),
        (BASE_R * 0.42, TOTAL_H * 0.56),
        (BASE_R * 0.34, TOTAL_H * 0.68),
        (BASE_R * 0.56, TOTAL_H * 0.72),
        (BASE_R * 0.34, TOTAL_H * 0.77),
        (0.0, TOTAL_H * 0.78),
    ]
    body = pk.revolve("pawn_body", prof, segs=64)
    pk.pbr(body, "{piece_preset}", color=PIECE_COLOR)

    collar = pk.torus("neck_collar", major_r=BASE_R * 0.46, minor_r=3.0, axis="z")
    pk.pbr(collar, "brass", color="#d4a84f")
    pk.place(collar, z=TOTAL_H * 0.72)

    head_r = BASE_R * 0.52
    head = s3d.sphere("pawn_head", d=head_r * 2.0)
    pk.pbr(head, "{piece_preset}", color=PIECE_COLOR)
    pk.place(head, z=TOTAL_H * 0.75)

    felt = pk.bevel_cyl("felt_pad", r=BASE_R * 0.92, h=2.5, bevel=0.4)
    pk.pbr(felt, "fabric", color="#1b4332")

    return pk.group("chess_pawn", felt, body, collar, head)
'''
    return ArchetypeSample(
        f"p3d_chess_{idx:03d}", "chess_pawn", "spherical_collectible",
        "Turned wooden Staunton chess pawn with green felt base pad, contoured lathe pedestal and waist, brass neck collar ring, and spherical finial head.",
        "ตัวหมากรุกเบี้ยไม้กลึง แผ่นสักหลาดรองฐาน ลำตัวกลึงคอดเอว แหวนคอทองเหลือง และหัวทรงกลมด้านบน",
        code,
    )


def gen_coffee_grinder(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 96, 118)
    h = _ri(rng, 92, 114)
    wood_preset = _pick(rng, ["wood_walnut", "wood_oak"])
    wood_hex = "#5c3b22" if wood_preset == "wood_walnut" else "#b88754"
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

BOX_W = {w}
BOX_H = {h}
WOOD_COLOR = "{wood_hex}"


def build():
    base = pk.bevel_box("grinder_base_trim", w=BOX_W + 10.0, d=BOX_W + 10.0, h=12.0, bevel=2.5)
    pk.pbr(base, "{wood_preset}", color=WOOD_COLOR)

    body = pk.bevel_box("grinder_box", w=BOX_W, d=BOX_W, h=BOX_H, bevel=3.5)
    pk.pbr(body, "{wood_preset}", color=WOOD_COLOR)
    pk.place(body, z=10.0)

    drawer = pk.bevel_box("coffee_drawer", w=BOX_W * 0.74, d=12.0, h=BOX_H * 0.42, bevel=2.0)
    pk.pbr(drawer, "{wood_preset}", color=WOOD_COLOR)
    pk.place(drawer, y=-(BOX_W * 0.5 + 3.0), z=20.0)

    drawer_knob = s3d.sphere("drawer_knob", d=14.0)
    pk.pbr(drawer_knob, "brass", color="#d4a84f")
    pk.place(drawer_knob, y=-(BOX_W * 0.5 + 14.0), z=20.0 + BOX_H * 0.21 - 7.0)

    top_z = 10.0 + BOX_H
    top_trim = pk.bevel_box("top_trim", w=BOX_W + 8.0, d=BOX_W + 8.0, h=10.0, bevel=2.5)
    pk.pbr(top_trim, "{wood_preset}", color=WOOD_COLOR)
    pk.place(top_trim, z=top_z - 2.0)

    hopper = pk.revolve("brass_hopper", [(20, 0), (34, 18), (44, 42), (40, 42), (30, 18), (16, 4)], segs=64, cap_ends=False)
    pk.pbr(hopper, "brass", color="#d4a84f")
    pk.place(hopper, z=top_z + 6.0)

    axle = pk.bevel_cyl("crank_axle", r=6.0, h=52.0, bevel=1.0)
    pk.pbr(axle, "anodized_metal", color="#22252b")
    pk.place(axle, z=top_z + 10.0)

    arm = pk.tube_path(
        "crank_arm",
        [(0.0, 0.0, top_z + 58.0), (48.0, 0.0, top_z + 66.0), (76.0, 0.0, top_z + 62.0)],
        radius=4.5,
        subdiv=4,
    )
    pk.pbr(arm, "anodized_metal", color="#22252b")

    knob = pk.revolve("crank_handle_knob", [(0, 0), (8, 4), (11, 22), (8, 32), (0, 32)], segs=32)
    pk.pbr(knob, "{wood_preset}", color=WOOD_COLOR)
    pk.place(knob, x=76.0, z=top_z + 60.0)

    return pk.group("vintage_coffee_grinder", base, body, drawer, drawer_knob, top_trim, hopper, axle, arm, knob)
'''
    return ArchetypeSample(
        f"p3d_grinder_{idx:03d}", "vintage_coffee_grinder", "drinkware_kitchen",
        "Vintage manual wooden coffee grinder with square wooden box, front pull drawer with brass knob, flared brass bean hopper on top, vertical axle, curved iron hand crank, and wooden handle knob.",
        "เครื่องบดกาแฟมือหมุนไม้วินเทจ ตัวกล่องไม้สี่เหลี่ยม ลิ้นชักด้านหน้าพร้อมลูกบิดทองเหลือง กรวยใส่เมล็ดกาแฟทองเหลืองด้านบน แกนกลาง และก้านมือหมุนพร้อมด้ามจับไม้",
        code,
    )


def gen_portable_cooler(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 260, 320)
    d = _ri(rng, 160, 200)
    h = _ri(rng, 180, 220)
    body_hex = _pick(rng, ["#dc2626", "#1d4ed8", "#15803d", "#e07a5f", "#2b6cb0"])
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

COOL_W = {w}
COOL_D = {d}
COOL_H = {h}
BODY_COLOR = "{body_hex}"


def build():
    body = pk.bevel_box("cooler_body", w=COOL_W, d=COOL_D, h=COOL_H * 0.78, bevel=10.0)
    pk.pbr(body, "satin_plastic", color=BODY_COLOR)

    lid = pk.bevel_box("cooler_lid", w=COOL_W + 6.0, d=COOL_D + 6.0, h=COOL_H * 0.24, bevel=8.0)
    pk.pbr(lid, "glossy_plastic", color="#f5f5f3")
    pk.place(lid, z=COOL_H * 0.76)

    # Front rubber latches
    latches = []
    for side, sx in (("left", -1.0), ("right", 1.0)):
        la = pk.bevel_box(f"latch_{{side}}", w=22.0, d=10.0, h=38.0, bevel=2.5)
        pk.pbr(la, "matte_rubber", color="#1e2229")
        pk.place(la, x=sx * (COOL_W * 0.28), y=-(COOL_D * 0.5 + 3.0), z=COOL_H * 0.66)
        latches.append(la)

    # Carry handle arcing from left side (-X) over lid to right side (+X)
    hx = COOL_W * 0.5 + 6.0
    hz = COOL_H * 0.72
    handle = pk.tube_path(
        "carry_bail",
        [(-hx, 0.0, hz), (-hx - 6.0, 0.0, COOL_H + 55.0), (hx + 6.0, 0.0, COOL_H + 55.0), (hx, 0.0, hz)],
        radius=6.5,
        subdiv=4,
    )
    pk.pbr(handle, "satin_plastic", color="#f5f5f3")

    grip = pk.bevel_cyl("handle_grip", r=10.0, h=76.0, bevel=2.5, center_z=True)
    pk.pbr(grip, "matte_rubber", color="#1e2229")
    pk.place(grip, z=COOL_H + 56.0, ry=90)

    return pk.group("portable_cooler", body, lid, *latches, handle, grip)
'''
    return ArchetypeSample(
        f"p3d_cooler_{idx:03d}", "portable_cooler", "electronics_everyday",
        "Hard-shell portable picnic cooler box with colored lower tub, glossy white insulated lid, twin front rubber latches, and swing carry handle with padded grip.",
        "กระติกน้ำแข็งพกพา ตัวถังขอบมน ฝาปิดสีขาวเงา ตัวล็อกยางคู่ด้านหน้า และหูหิ้วโค้งพร้อมปลอกจับยาง",
        code,
    )


def gen_bookshelf_speaker(rng: random.Random, idx: int) -> ArchetypeSample:
    w = _ri(rng, 165, 200)
    d = _ri(rng, 195, 235)
    h = _ri(rng, 270, 320)
    wood_preset = _pick(rng, ["wood_walnut", "wood_oak", "matte_plastic"])
    wood_hex = "#5c3b22" if wood_preset == "wood_walnut" else ("#b88754" if wood_preset == "wood_oak" else "#1f2228")
    code = f'''import math
import sand3d as s3d
import p3d_kit as pk

CAB_W = {w}
CAB_D = {d}
CAB_H = {h}
CAB_COLOR = "{wood_hex}"


def build():
    cab = pk.bevel_box("speaker_cabinet", w=CAB_W, d=CAB_D, h=CAB_H, bevel=6.0)
    pk.pbr(cab, "{wood_preset}", color=CAB_COLOR)

    baffle = pk.bevel_box("front_baffle", w=CAB_W - 14.0, d=6.0, h=CAB_H - 14.0, bevel=2.0)
    pk.pbr(baffle, "matte_plastic", color="#1b1e24")
    pk.place(baffle, y=-(CAB_D * 0.5 - 1.0), z=7.0)

    # Large lower woofer facing FRONT (-Y)
    wr = CAB_W * 0.34
    wz = CAB_H * 0.34
    w_ring = pk.rounded_ring("woofer_surround", outer_r=wr, inner_r=wr - 7.0, h=6.0, bevel=1.2, center_z=True)
    pk.pbr(w_ring, "anodized_metal", color="#2d323b")
    pk.place(w_ring, y=-(CAB_D * 0.5 + 2.0), z=wz, rx=90)

    w_cone = pk.bevel_cyl("woofer_cone", r=wr - 6.0, h=4.0, bevel=1.5, center_z=True)
    pk.pbr(w_cone, "satin_plastic", color="#c99b42")
    pk.place(w_cone, y=-(CAB_D * 0.5 + 1.0), z=wz, rx=90)

    w_cap = s3d.sphere("woofer_dustcap", d=wr * 0.62)
    pk.pbr(w_cap, "matte_plastic", color="#16181c")
    pk.place(w_cap, y=-(CAB_D * 0.5 + 1.5), z=wz - wr * 0.31)

    # Upper silk-dome tweeter facing FRONT (-Y)
    tr = CAB_W * 0.16
    tz = CAB_H * 0.76
    t_ring = pk.rounded_ring("tweeter_plate", outer_r=tr, inner_r=tr - 5.0, h=5.0, bevel=1.0, center_z=True)
    pk.pbr(t_ring, "brushed_steel", color="#cfd5dc")
    pk.place(t_ring, y=-(CAB_D * 0.5 + 2.0), z=tz, rx=90)

    t_dome = s3d.sphere("tweeter_dome", d=tr * 1.1)
    pk.pbr(t_dome, "glossy_plastic", color="#181a1f")
    pk.place(t_dome, y=-(CAB_D * 0.5 + 1.5), z=tz - tr * 0.55)

    return pk.group("bookshelf_speaker", cab, baffle, w_ring, w_cone, w_cap, t_ring, t_dome)
'''
    return ArchetypeSample(
        f"p3d_bookshelf_spk_{idx:03d}", "bookshelf_speaker", "audio_wearable",
        "Hi-fi studio monitor bookshelf speaker with wooden cabinet, matte black front baffle, large lower Kevlar-gold woofer with dustcap, and upper dome tweeter with metallic waveguide ring.",
        "ลำโพงมอนิเตอร์สตูดิโอวางหิ้ง ตู้ไม้ แผงหน้าสีดำด้าน ดอกวูฟเฟอร์ขนาดใหญ่ด้านล่างพร้อมกรวยสีทอง และดอกทวีตเตอร์ด้านบนพร้อมวงแหวนโลหะ",
        code,
    )


ALL_TRAINING_GENERATORS: list[tuple[str, Callable[[random.Random, int], ArchetypeSample], int]] = [
    ("capture_sphere_classic", gen_capture_sphere_classic, 22),
    ("capture_sphere_h_band", gen_capture_sphere_h_band, 24),
    ("capture_sphere_striped", gen_capture_sphere_striped, 18),
    ("desktop_globe", gen_desktop_globe, 18),
    ("rangefinder_camera", gen_rangefinder_camera, 24),
    ("dslr_camera", gen_dslr_camera, 20),
    ("table_telescope", gen_table_telescope, 18),
    ("over_ear_headphones", gen_over_ear_headphones, 24),
    ("portable_bluetooth_speaker", gen_portable_speaker, 20),
    ("analog_wristwatch", gen_analog_wristwatch, 18),
    ("studio_turntable", gen_studio_turntable, 18),
    ("architect_desk_lamp", gen_architect_desk_lamp, 24),
    ("mushroom_table_lamp", gen_mushroom_lamp, 20),
    ("camping_lantern", gen_camping_lantern, 18),
    ("espresso_mug_saucer", gen_espresso_mug_saucer, 18),
    ("thermos_bottle", gen_thermos_bottle, 18),
    ("electric_toaster", gen_electric_toaster, 18),
    ("table_fan", gen_table_fan, 18),
    ("claw_hammer", gen_claw_hammer, 18),
    ("hand_dumbbell", gen_hand_dumbbell, 18),
    ("mechanical_valve", gen_mechanical_valve, 18),
    ("midcentury_armchair", gen_midcentury_armchair, 18),
    ("toy_race_car", gen_toy_race_car, 18),
    ("modern_desk_monitor", gen_desk_monitor, 18),
    ("mechanical_keyboard", gen_mechanical_keyboard, 16),
    ("twin_bell_clock", gen_desk_clock, 18),
    ("watering_can", gen_watering_can, 18),
    ("chess_pawn", gen_chess_pawn_set, 16),
    ("vintage_coffee_grinder", gen_coffee_grinder, 16),
    ("portable_cooler", gen_portable_cooler, 16),
    ("bookshelf_speaker", gen_bookshelf_speaker, 16),
]


def generate_all_p3d_samples(seed: int = 2026) -> list[ArchetypeSample]:
    rng = random.Random(seed)
    out: list[ArchetypeSample] = []
    for _name, fn, count in ALL_TRAINING_GENERATORS:
        for i in range(count):
            out.append(fn(rng, i))
    return out
