"""Curated high-craft parametric multi-part sand3d 1.7.0 recipes (Furniture & Everyday Objects).

Designed specifically for Pocket3D Hybrid Studio Retrieve-then-Edit + Live Parametric Sliders:
  - Clean, readable, multi-part assemblies (4-14 distinct parts)
  - Rich named millimeter dimensions, hex colors, and PBR material presets
  - Guaranteed fast compilation in sand3d 1.7.0 + Blender 5.2.5 LTS
"""
from __future__ import annotations

from typing import Any

CURATED_RICH_RECIPES: list[dict[str, Any]] = [
    {
        "id": "curated-wooden_dining_table",
        "family": "furniture table dining table",
        "name_en": "Wooden Dining Table (4-Leg Parametric)",
        "name_th": "โต๊ะไม้ทานอาหาร 4 ขา (ปรับขนาด/สีสด)",
        "desc_en": "Multi-part rectangular dining table with beveled wooden tabletop, apron frame, and 4 tapered corner legs.",
        "desc_th": "โต๊ะไม้สี่เหลี่ยมพร้อมขอบใต้โต๊ะและขาไม้ 4 ขา ปรับความกว้าง ยาว สูง หนา และสีวัสดุได้ทันที",
        "tags": ["table", "dining table", "wood table", "furniture", "desk", "โต๊ะ", "โต๊ะไม้", "โต๊ะอาหาร", "เฟอร์นิเจอร์"],
        "code": '''import sand3d as s3d


def wooden_dining_table(
    width=1200.0,
    depth=750.0,
    height=750.0,
    top_t=36.0,
    leg_d=52.0,
    apron_h=70.0,
    inset=65.0,
):
    leg_h = height - top_t
    top = s3d.at(s3d.box("tabletop", width, depth, top_t), z=leg_h)
    top = s3d.fillet(top, r=4.0)
    s3d.material(top, "walnut", color="#7c5333", roughness=0.45)

    apron_w = width - 2.0 * inset
    apron_d = depth - 2.0 * inset
    apron_t = 22.0
    apron_z = leg_h - apron_h

    apron_f = s3d.at(s3d.box("apron_front", apron_w, apron_t, apron_h), y=-apron_d / 2.0, z=apron_z)
    apron_b = s3d.at(s3d.box("apron_back", apron_w, apron_t, apron_h), y=apron_d / 2.0, z=apron_z)
    apron_l = s3d.at(s3d.box("apron_left", apron_t, apron_d, apron_h), x=-apron_w / 2.0, z=apron_z)
    apron_r = s3d.at(s3d.box("apron_right", apron_t, apron_d, apron_h), x=apron_w / 2.0, z=apron_z)
    aprons = s3d.join(apron_f, apron_b, apron_l, apron_r)
    s3d.material(aprons, "oak", color="#684428", roughness=0.52)

    lx = apron_w / 2.0
    ly = apron_d / 2.0
    legs = []
    for idx, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        leg = s3d.at(
            s3d.cone(f"leg_{idx}", d=leg_d * 0.72, h=leg_h, d2=leg_d),
            x=sx * lx,
            y=sy * ly,
            z=0.0,
        )
        s3d.material(leg, "oak", color="#5b3a22", roughness=0.55)
        legs.append(leg)

    return s3d.assembly("wooden_dining_table", top, aprons, *legs)
''',
    },
    {
        "id": "curated-round_coffee_table",
        "family": "furniture table coffee table round table",
        "name_en": "Round Coffee Table (Lower Shelf)",
        "name_th": "โต๊ะกลางทรงกลมพร้อมชั้นวางล่าง",
        "desc_en": "Circular Scandinavian coffee table with thick round top, lower storage tier, and 4 cylindrical legs.",
        "desc_th": "โต๊ะกลางทรงกลมสไตล์มินิมอล มีท็อปกลม ชั้นวางด้านล่าง และขาไม้ 4 ขา",
        "tags": ["table", "coffee table", "round table", "side table", "furniture", "โต๊ะ", "โต๊ะกลม", "โต๊ะกลาง", "โต๊ะกาแฟ"],
        "code": '''import math
import sand3d as s3d


def round_coffee_table(
    top_d=780.0,
    height=440.0,
    top_t=28.0,
    shelf_z=145.0,
    leg_d=36.0,
):
    leg_h = height - top_t
    top = s3d.at(s3d.cylinder("round_top", d=top_d, h=top_t), z=leg_h)
    top = s3d.fillet(top, r=4.0)
    s3d.material(top, "oak", color="#c69c6d", roughness=0.42)

    shelf_d = top_d * 0.76
    shelf = s3d.at(s3d.cylinder("lower_shelf", d=shelf_d, h=18.0), z=shelf_z)
    s3d.material(shelf, "oak", color="#b4895b", roughness=0.5)

    ring_r = top_d * 0.36
    legs = []
    for idx in range(4):
        ang = math.radians(45 + idx * 90)
        leg = s3d.at(
            s3d.cone(f"leg_{idx + 1}", d=leg_d * 0.72, h=leg_h, d2=leg_d),
            x=ring_r * math.cos(ang),
            y=ring_r * math.sin(ang),
            z=0.0,
        )
        s3d.material(leg, "walnut", color="#5a3b24", roughness=0.52)
        legs.append(leg)

    return s3d.assembly("round_coffee_table", top, shelf, *legs)
''',
    },
    {
        "id": "curated-wooden_dining_chair",
        "family": "furniture chair dining chair seat",
        "name_en": "Wooden Dining Chair (Slatted Backrest)",
        "name_th": "เก้าอี้ไม้มีพนักพิง (ปรับสัดส่วนสด)",
        "desc_en": "Multi-part dining chair with cushioned seat, 4 legs, side stretchers, tall rear posts, and slatted backrest.",
        "desc_th": "เก้าอี้ไม้พร้อมเบาะรองนั่ง ขา 4 ขา คานยึดข้าง เสาพนักพิง และระแนงพนักพิงหลัง",
        "tags": ["chair", "dining chair", "seat", "wooden chair", "furniture", "เก้าอี้", "เก้าอี้ไม้", "พนักพิง", "เฟอร์นิเจอร์"],
        "code": '''import sand3d as s3d


def wooden_dining_chair(
    seat_w=450.0,
    seat_d=440.0,
    seat_h=450.0,
    back_h=430.0,
    leg_w=34.0,
    seat_t=36.0,
):
    seat = s3d.at(s3d.box("seat_cushion", seat_w, seat_d, seat_t), z=seat_h - seat_t)
    seat = s3d.fillet(seat, r=6.0)
    s3d.material(seat, "fabric", color="#d8cfc4", roughness=0.82)

    frame_z = seat_h - seat_t - 34.0
    frame = s3d.at(s3d.box("seat_frame", seat_w - 28.0, seat_d - 28.0, 34.0), z=frame_z)
    s3d.material(frame, "oak", color="#9c6f44", roughness=0.52)

    lx = seat_w / 2.0 - leg_w * 0.75
    ly = seat_d / 2.0 - leg_w * 0.75
    fl = s3d.at(s3d.box("front_left_leg", leg_w, leg_w, seat_h - seat_t), x=-lx, y=-ly, z=0.0)
    fr = s3d.at(s3d.box("front_right_leg", leg_w, leg_w, seat_h - seat_t), x=lx, y=-ly, z=0.0)
    bl = s3d.at(s3d.box("back_left_post", leg_w, leg_w, seat_h + back_h), x=-lx, y=ly, z=0.0)
    br = s3d.at(s3d.box("back_right_post", leg_w, leg_w, seat_h + back_h), x=lx, y=ly, z=0.0)

    rail_l = s3d.at(s3d.box("stretcher_left", 20.0, ly * 2.0, 24.0), x=-lx, z=155.0)
    rail_r = s3d.at(s3d.box("stretcher_right", 20.0, ly * 2.0, 24.0), x=lx, z=155.0)
    rail_f = s3d.at(s3d.box("stretcher_front", lx * 2.0, 20.0, 24.0), y=-ly, z=155.0)

    top_rail = s3d.at(s3d.box("back_top_rail", seat_w - 16.0, 26.0, 72.0), y=ly, z=seat_h + back_h - 82.0)
    mid_rail = s3d.at(s3d.box("back_mid_rail", seat_w - 36.0, 20.0, 44.0), y=ly, z=seat_h + back_h * 0.45)

    wood_parts = [fl, fr, bl, br, rail_l, rail_r, rail_f, top_rail, mid_rail]
    for p in wood_parts:
        s3d.material(p, "oak", color="#9c6f44", roughness=0.5)

    return s3d.assembly("wooden_dining_chair", seat, frame, *wood_parts)
''',
    },
    {
        "id": "curated-modern_office_desk",
        "family": "furniture desk office desk computer table",
        "name_en": "Modern Office Desk (Drawer Pedestal)",
        "name_th": "โต๊ะทำงานโมเดิร์นพร้อมลิ้นชัก",
        "desc_en": "Industrial-modern office desk with wide wood desktop, black steel leg frames, and 3-drawer side pedestal.",
        "desc_th": "โต๊ะทำงานสไตล์โมเดิร์น ท็อปไม้กว้าง โครงขาเหล็กสีดำ พร้อมตู้ลิ้นชัก 3 ชั้นด้านข้าง",
        "tags": ["desk", "office desk", "table", "workstation", "drawer", "furniture", "โต๊ะทำงาน", "โต๊ะคอม", "โต๊ะ", "ลิ้นชัก"],
        "code": '''import sand3d as s3d


def modern_office_desk(
    width=1400.0,
    depth=700.0,
    height=740.0,
    top_t=30.0,
    drawer_w=380.0,
    leg_t=40.0,
):
    leg_h = height - top_t
    top = s3d.at(s3d.box("desktop", width, depth, top_t), z=leg_h)
    top = s3d.fillet(top, r=3.0)
    s3d.material(top, "walnut", color="#8c6239", roughness=0.42)

    # Left steel U-frame leg
    lx = -width / 2.0 + 75.0
    ly = depth / 2.0 - 55.0
    l_front = s3d.at(s3d.box("left_leg_front", leg_t, leg_t, leg_h), x=lx, y=-ly, z=0.0)
    l_back = s3d.at(s3d.box("left_leg_back", leg_t, leg_t, leg_h), x=lx, y=ly, z=0.0)
    l_bot = s3d.at(s3d.box("left_foot_bar", leg_t, depth - 70.0, leg_t * 0.75), x=lx, z=0.0)
    l_top = s3d.at(s3d.box("left_top_bar", leg_t, depth - 70.0, leg_t * 0.75), x=lx, z=leg_h - leg_t * 0.75)
    back_beam = s3d.at(s3d.box("rear_beam", width - 220.0, 30.0, 55.0), y=ly - 15.0, z=leg_h - 65.0)
    steel = s3d.join(l_front, l_back, l_bot, l_top, back_beam)
    s3d.material(steel, "painted_metal", color="#23272e", roughness=0.38)

    # Right 3-drawer cabinet pedestal
    cab_x = width / 2.0 - drawer_w / 2.0 - 35.0
    cab_d = depth - 60.0
    cab_h = leg_h - 20.0
    cabinet = s3d.at(s3d.box("drawer_cabinet", drawer_w, cab_d, cab_h), x=cab_x, z=20.0)
    s3d.material(cabinet, "painted_metal", color="#2d333b", roughness=0.45)

    drawers = []
    handles = []
    dh = (cab_h - 48.0) / 3.0
    for idx in range(3):
        dz = 32.0 + idx * (dh + 12.0)
        face = s3d.at(
            s3d.box(f"drawer_face_{idx + 1}", drawer_w - 22.0, 18.0, dh),
            x=cab_x,
            y=-cab_d / 2.0 - 9.0,
            z=dz,
        )
        s3d.material(face, "walnut", color="#a3754a", roughness=0.45)
        drawers.append(face)

        hdl = s3d.at(
            s3d.box(f"drawer_handle_{idx + 1}", 95.0, 14.0, 12.0),
            x=cab_x,
            y=-cab_d / 2.0 - 22.0,
            z=dz + dh * 0.55,
        )
        s3d.material(hdl, "brushed_steel", color="#c9cfd6", roughness=0.25)
        handles.append(hdl)

    return s3d.assembly("modern_office_desk", top, steel, cabinet, *drawers, *handles)
''',
    },
    {
        "id": "curated-bookshelf_rack",
        "family": "furniture shelf bookshelf rack bookcase cabinet",
        "name_en": "4-Tier Bookshelf Rack (Parametric)",
        "name_th": "ชั้นวางหนังสือ 4 ชั้น (ปรับขนาดสด)",
        "desc_en": "Multi-tier vertical bookcase with solid side panels, rear panel, base plinth, and 5 horizontal shelves.",
        "desc_th": "ชั้นวางหนังสือไม้ 4 ช่อง พร้อมแผงข้าง แผ่นหลัง ฐานล่าง และชั้นวางปรับความกว้าง/สูงได้",
        "tags": ["shelf", "bookshelf", "bookcase", "rack", "storage", "cabinet", "furniture", "ชั้นวาง", "ชั้นหนังสือ", "ตู้หนังสือ"],
        "code": '''import sand3d as s3d


def bookshelf_rack(
    width=820.0,
    depth=320.0,
    height=1520.0,
    board_t=24.0,
    plinth_h=75.0,
):
    side_l = s3d.at(s3d.box("left_panel", board_t, depth, height), x=-width / 2.0 + board_t / 2.0, z=0.0)
    side_r = s3d.at(s3d.box("right_panel", board_t, depth, height), x=width / 2.0 - board_t / 2.0, z=0.0)
    back = s3d.at(
        s3d.box("back_panel", width - 2.0 * board_t, 10.0, height - plinth_h),
        y=depth / 2.0 - 12.0,
        z=plinth_h,
    )
    plinth = s3d.at(
        s3d.box("base_plinth", width - 2.0 * board_t, depth - 30.0, plinth_h),
        y=10.0,
        z=0.0,
    )

    inner_w = width - 2.0 * board_t
    usable_h = height - plinth_h - board_t
    shelves = []
    for idx in range(5):
        sz = plinth_h + idx * (usable_h / 4.0)
        sh = s3d.at(s3d.box(f"shelf_{idx + 1}", inner_w, depth - 16.0, board_t), y=-4.0, z=sz)
        s3d.material(sh, "oak", color="#b98b5b", roughness=0.48)
        shelves.append(sh)

    for p in (side_l, side_r, plinth):
        s3d.material(p, "oak", color="#a67849", roughness=0.5)
    s3d.material(back, "birch", color="#d8be98", roughness=0.58)

    return s3d.assembly("bookshelf_rack", side_l, side_r, back, plinth, *shelves)
''',
    },
    {
        "id": "curated-modern_sofa",
        "family": "furniture sofa couch armchair seating",
        "name_en": "Modern 3-Seater Sofa (Parametric)",
        "name_th": "โซฟา 3 ที่นั่งสไตล์โมเดิร์น",
        "desc_en": "3-seater upholstered sofa with wooden legs, wide armrests, 3 seat cushions, and 3 backrest pillows.",
        "desc_th": "โซฟาผ้า 3 ที่นั่งพร้อมที่วางแขน เบาะนั่ง 3 ชิ้น หมอนพนักพิง 3 ใบ และขาไม้ 4 ขา",
        "tags": ["sofa", "couch", "furniture", "seating", "armchair", "living room", "โซฟา", "เก้าอี้นวม", "เฟอร์นิเจอร์"],
        "code": '''import sand3d as s3d


def modern_sofa(
    width=1950.0,
    depth=860.0,
    seat_h=430.0,
    back_h=820.0,
    arm_w=150.0,
    leg_h=140.0,
):
    base_h = 140.0
    base = s3d.at(s3d.box("sofa_base", width, depth, base_h), z=leg_h)
    base = s3d.fillet(base, r=8.0)
    s3d.material(base, "fabric", color="#4a5d66", roughness=0.88)

    arm_h = 440.0
    arm_l = s3d.at(s3d.box("arm_left", arm_w, depth, arm_h), x=-width / 2.0 + arm_w / 2.0, z=leg_h + base_h)
    arm_r = s3d.at(s3d.box("arm_right", arm_w, depth, arm_h), x=width / 2.0 - arm_w / 2.0, z=leg_h + base_h)
    back_frame = s3d.at(
        s3d.box("back_frame", width - 2.0 * arm_w, 160.0, back_h - leg_h - base_h),
        y=depth / 2.0 - 80.0,
        z=leg_h + base_h,
    )
    for p in (arm_l, arm_r, back_frame):
        s3d.material(p, "fabric", color="#4a5d66", roughness=0.88)

    inner_w = width - 2.0 * arm_w - 24.0
    cush_w = (inner_w - 24.0) / 3.0
    cush_h = max(110.0, seat_h - leg_h - base_h)
    cushions = []
    for idx in range(3):
        cx = -inner_w / 2.0 + cush_w / 2.0 + idx * (cush_w + 12.0)
        sc = s3d.at(
            s3d.box(f"seat_cushion_{idx + 1}", cush_w, depth - 185.0, cush_h),
            x=cx,
            y=-75.0,
            z=leg_h + base_h,
        )
        sc = s3d.fillet(sc, r=14.0)
        s3d.material(sc, "fabric", color="#5c727d", roughness=0.85)
        cushions.append(sc)

        bc = s3d.at(
            s3d.box(f"back_pillow_{idx + 1}", cush_w - 10.0, 150.0, 340.0),
            x=cx,
            y=depth / 2.0 - 220.0,
            z=leg_h + base_h + cush_h - 10.0,
        )
        bc = s3d.fillet(bc, r=18.0)
        s3d.material(bc, "fabric", color="#68808c", roughness=0.85)
        cushions.append(bc)

    legs = []
    lx = width / 2.0 - 110.0
    ly = depth / 2.0 - 100.0
    for idx, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        leg = s3d.at(s3d.cone(f"leg_{idx}", d=34.0, h=leg_h, d2=50.0), x=sx * lx, y=sy * ly, z=0.0)
        s3d.material(leg, "walnut", color="#5a3921", roughness=0.5)
        legs.append(leg)

    return s3d.assembly("modern_sofa", base, arm_l, arm_r, back_frame, *cushions, *legs)
''',
    },
    {
        "id": "curated-bar_stool",
        "family": "furniture stool bar stool chair",
        "name_en": "Modern Bar Stool (Footrest Ring)",
        "name_th": "เก้าอี้สตูลบาร์ทรงสูงพร้อมห่วงพักเท้า",
        "desc_en": "Tall cafe bar stool with round wooden seat, 4 steel legs, and circular brass footrest ring.",
        "desc_th": "เก้าอี้สตูลบาร์เบาะไม้กลม ขาเหล็ก 4 ขา และห่วงพักเท้าทองเหลืองรอบตัว",
        "tags": ["stool", "bar stool", "chair", "seat", "furniture", "เก้าอี้", "สตูล", "เก้าอี้บาร์"],
        "code": '''import math
import sand3d as s3d


def bar_stool(
    seat_d=340.0,
    height=680.0,
    seat_t=36.0,
    leg_d=24.0,
    footrest_z=230.0,
):
    leg_h = height - seat_t
    seat = s3d.at(s3d.cylinder("stool_seat", d=seat_d, h=seat_t), z=leg_h)
    seat = s3d.fillet(seat, r=5.0)
    s3d.material(seat, "oak", color="#b8844f", roughness=0.45)

    ring_r = seat_d * 0.42
    footrest = s3d.at(s3d.torus("footrest_ring", d=ring_r * 2.0, d_wire=18.0), z=footrest_z)
    s3d.material(footrest, "brass", color="#c7a048", roughness=0.3)

    legs = []
    for idx in range(4):
        ang = math.radians(45 + idx * 90)
        leg = s3d.at(
            s3d.cylinder(f"stool_leg_{idx + 1}", d=leg_d, h=leg_h),
            x=ring_r * math.cos(ang),
            y=ring_r * math.sin(ang),
            z=0.0,
        )
        s3d.material(leg, "painted_metal", color="#22252a", roughness=0.4)
        legs.append(leg)

    return s3d.assembly("bar_stool", seat, footrest, *legs)
''',
    },
    {
        "id": "curated-floor_lamp",
        "family": "lighting lamp floor lamp standing lamp",
        "name_en": "Studio Floor Lamp (Standing)",
        "name_th": "โคมไฟตั้งพื้นสตูดิโอ",
        "desc_en": "Tall minimalist standing floor lamp with weighted circular base, slender brass pole, wide drum shade, and bulb.",
        "desc_th": "โคมไฟตั้งพื้นทรงสูง ฐานกลมหนัก ก้านทองเหลืองเรียวยาว โป๊ะโคมทรงกรวย และหลอดไฟ",
        "tags": ["lamp", "floor lamp", "lighting", "light", "furniture", "โคมไฟ", "โคมไฟตั้งพื้น", "ไฟ"],
        "code": '''import sand3d as s3d


def studio_floor_lamp(
    base_d=280.0,
    base_h=28.0,
    pole_d=22.0,
    pole_h=1380.0,
    shade_d=360.0,
    shade_top_d=240.0,
    shade_h=240.0,
):
    base = s3d.cylinder("lamp_base", d=base_d, h=base_h)
    base = s3d.fillet(base, r=4.0)
    s3d.material(base, "marble", color="#2f353b", roughness=0.35)

    collar = s3d.at(s3d.cylinder("pole_collar", d=pole_d * 2.1, h=30.0), z=base_h)
    pole = s3d.at(s3d.cylinder("lamp_pole", d=pole_d, h=pole_h), z=base_h)
    for p in (collar, pole):
        s3d.material(p, "brass", color="#cba34c", roughness=0.28)

    bulb = s3d.at(s3d.sphere("glow_bulb", d=68.0), z=base_h + pole_h - 45.0)
    s3d.material(bulb, "glass", color="#fff4d6", roughness=0.15)

    shade = s3d.at(
        s3d.cone("lamp_shade", d=shade_d, h=shade_h, d2=shade_top_d),
        z=base_h + pole_h - 90.0,
    )
    s3d.material(shade, "fabric", color="#efe7d8", roughness=0.82)

    return s3d.assembly("studio_floor_lamp", base, collar, pole, bulb, shade)
''',
    },
    {
        "id": "curated-bed_frame",
        "family": "furniture bed bed frame bedroom",
        "name_en": "Modern Platform Bed (Headboard & Pillows)",
        "name_th": "เตียงนอนพร้อมหัวเตียงและหมอน",
        "desc_en": "Queen-style platform bed frame with wooden headboard, thick mattress, 2 sleeping pillows, and 4 short legs.",
        "desc_th": "เตียงนอนโครงไม้พร้อมหัวเตียง ที่นอนหนา หมอนหนุน 2 ใบ และขาเตียง 4 ขา",
        "tags": ["bed", "bed frame", "mattress", "bedroom", "furniture", "เตียง", "เตียงนอน", "ห้องนอน"],
        "code": '''import sand3d as s3d


def platform_bed(
    width=1560.0,
    length=2040.0,
    frame_h=220.0,
    leg_h=140.0,
    headboard_h=960.0,
    mattress_h=230.0,
):
    frame = s3d.at(s3d.box("bed_frame", width, length, frame_h), z=leg_h)
    s3d.material(frame, "oak", color="#9f7247", roughness=0.5)

    headboard = s3d.at(
        s3d.box("headboard", width, 65.0, headboard_h - leg_h),
        y=length / 2.0 - 32.5,
        z=leg_h,
    )
    headboard = s3d.fillet(headboard, r=6.0)
    s3d.material(headboard, "oak", color="#8c6239", roughness=0.48)

    mattress = s3d.at(
        s3d.box("mattress", width - 70.0, length - 110.0, mattress_h),
        y=-25.0,
        z=leg_h + frame_h - 35.0,
    )
    mattress = s3d.fillet(mattress, r=18.0)
    s3d.material(mattress, "fabric", color="#f2efe9", roughness=0.88)

    pillow_z = leg_h + frame_h - 35.0 + mattress_h
    pillow_y = length / 2.0 - 290.0
    p_l = s3d.at(s3d.box("pillow_left", 580.0, 360.0, 125.0), x=-340.0, y=pillow_y, z=pillow_z)
    p_r = s3d.at(s3d.box("pillow_right", 580.0, 360.0, 125.0), x=340.0, y=pillow_y, z=pillow_z)
    for p in (p_l, p_r):
        p = s3d.fillet(p, r=24.0)
        s3d.material(p, "fabric", color="#d8e1e8", roughness=0.85)

    legs = []
    lx = width / 2.0 - 95.0
    ly = length / 2.0 - 110.0
    for idx, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)], 1):
        leg = s3d.at(s3d.box(f"bed_leg_{idx}", 65.0, 65.0, leg_h), x=sx * lx, y=sy * ly, z=0.0)
        s3d.material(leg, "walnut", color="#5d3d23", roughness=0.52)
        legs.append(leg)

    return s3d.assembly("platform_bed", frame, headboard, mattress, p_l, p_r, *legs)
''',
    },
    {
        "id": "curated-ceramic_coffee_mug",
        "family": "tableware mug cup coffee mug drinkware",
        "name_en": "Ceramic Coffee Mug (Hollow + Handle)",
        "name_th": "แก้วกาแฟเซรามิกพร้อมหูจับและจานรอง",
        "desc_en": "Hollow ceramic coffee mug with side C-handle, thick base, and matching saucer plate.",
        "desc_th": "แก้วกาแฟเซรามิกเจาะกลวงด้านในพร้อมหูจับโค้งและจานรองแก้ว ปรับขนาดและสีได้",
        "tags": ["mug", "cup", "coffee", "tableware", "ceramic", "แก้ว", "แก้วกาแฟ", "ถ้วย"],
        "code": '''import sand3d as s3d


def ceramic_coffee_mug(
    cup_d=84.0,
    cup_h=96.0,
    wall_t=6.5,
    handle_d=46.0,
    saucer_d=142.0,
):
    saucer = s3d.cone("saucer", d=saucer_d * 0.65, h=12.0, d2=saucer_d)
    s3d.material(saucer, "ceramic", color="#ebe5db", roughness=0.25)

    outer = s3d.at(s3d.cylinder("mug_outer", d=cup_d, h=cup_h), z=12.0)
    inner = s3d.at(s3d.cylinder("mug_inner", d=cup_d - 2.0 * wall_t, h=cup_h), z=12.0 + wall_t + 2.0)
    body = s3d.cut(outer, inner)
    s3d.material(body, "ceramic", color="#2d6a6a", roughness=0.22)

    handle = s3d.at(
        s3d.torus("mug_handle", d=handle_d, d_wire=10.0),
        rx=90,
        x=cup_d / 2.0 + handle_d * 0.25,
        z=12.0 + cup_h * 0.52,
    )
    s3d.material(handle, "ceramic", color="#2d6a6a", roughness=0.22)

    return s3d.assembly("ceramic_coffee_mug", saucer, body, handle)
''',
    },
    {
        "id": "curated-decorative_vase",
        "family": "decor vase ceramic pot urn",
        "name_en": "Sculpted Ceramic Vase (Lofted)",
        "name_th": "แจกันเซรามิกทรงโค้ง",
        "desc_en": "Sculpted multi-station lofted ceramic vase with flared lip collar and weighted foot ring.",
        "desc_th": "แจกันเซรามิกทรงโค้งเว้า ปากบาน และฐานรอง ปรับความกว้าง สูง และสีเซรามิกได้",
        "tags": ["vase", "pot", "decor", "ceramic", "แจกัน", "กระถาง", "ของแต่งบ้าน"],
        "code": '''import sand3d as s3d


def ceramic_vase(
    base_d=96.0,
    belly_d=154.0,
    neck_d=68.0,
    rim_d=88.0,
    height=265.0,
):
    foot = s3d.cylinder("vase_foot", d=base_d * 0.88, h=12.0)
    s3d.material(foot, "ceramic", color="#c7b8a1", roughness=0.45)

    body = s3d.loft(
        "vase_body",
        s3d.station(10.0, base_d, base_d, n=2),
        s3d.station(height * 0.34, belly_d, belly_d, n=2),
        s3d.station(height * 0.68, belly_d * 0.72, belly_d * 0.72, n=2),
        s3d.station(height * 0.86, neck_d, neck_d, n=2),
        s3d.station(height, rim_d, rim_d, n=2),
    )
    cavity = s3d.at(s3d.cylinder("vase_cavity", d=neck_d * 0.72, h=height * 0.65), z=height * 0.40)
    body = s3d.cut(body, cavity)
    s3d.material(body, "ceramic", color="#c46b47", roughness=0.3)

    lip = s3d.at(s3d.torus("vase_rim", d=rim_d - 6.0, d_wire=8.0), z=height - 2.0)
    s3d.material(lip, "ceramic", color="#d88662", roughness=0.25)

    return s3d.assembly("ceramic_vase", foot, body, lip)
''',
    },
]
