import sand3d as s3d


def pallet_stack():
    base = s3d.at(pallet_base(), z=0)
    stack = s3d.at(lower_tier(), z=118)
    return s3d.assembly("pallet_stack", base, stack)


def pallet_base(w=1196, d=1200, h=118, runner=108, plank=21, block_d=42, pitch=572, slat=68, deck_pitch=140):
    runners = s3d.at(s3d.box("bottom_boards", w=runner, d=d, h=plank), on=s3d.grid(nx=3, px=(w-runner)/2))
    blocks = s3d.at(s3d.box("support_blocks", w=w, d=block_d, h=h-2*plank), on=s3d.grid(nx=1, ny=3, py=pitch), z=plank-1)
    deck = s3d.at(s3d.box("deck_slats", w=slat, d=d, h=plank), on=s3d.grid(nx=7, px=deck_pitch), z=h-plank)
    edge = s3d.at(s3d.box("edge_board", w=runner, d=d, h=plank), x=(w-runner)/2, z=h-plank)
    twin = s3d.transform(s3d.copy(edge), mirror="x")
    for ob in (runners, blocks, deck, edge, twin):
        s3d.material(ob, kind="pine", color="#96816a")
    return s3d.group("pallet_base", runners, blocks, deck, edge, twin)


def lower_tier(w=1110, d=1244, h=326, r=12, bottom_w=1150, top_w=1160, wall=8, carton_w=440, carton_d=600, carton_h=154, carton_x=316, carton_y=300, carton_z=162, divider_x=-90, divider_d=195):
    solid = s3d.loft("lower_bundle",
        s3d.at(s3d.rect(w=bottom_w, d=d-10, r=r), z=0),
        s3d.at(s3d.rect(w=w, d=d-6, r=r), z=78),
        s3d.at(s3d.rect(w=w, d=d, r=r), z=172),
        s3d.at(s3d.rect(w=w+12, d=d+10, r=r), z=258),
        s3d.at(s3d.rect(w=top_w, d=d, r=r), z=h))
    s3d.shell(solid, t=wall, open="start end")
    carton = s3d.shell(s3d.box("lower_carton", w=carton_w, d=carton_d, h=carton_h), t=wall, open="-Y bottom top")
    carton = s3d.at(carton, x=carton_x, y=carton_y, z=carton_z)
    divider = s3d.at(s3d.box("lower_divider", w=wall, d=divider_d, h=carton_h), x=divider_x, y=-divider_d/2, z=carton_z)
    for ob in (solid, carton, divider):
        s3d.material(ob, kind="plastic", color="#b5a58a", roughness=0.75)
    middle = s3d.at(middle_tier(), z=316)
    return s3d.group("lower_tier", solid, carton, divider, middle)


def middle_tier(w=1170, d=1230, h=212, r=12, wall=8, carton_w=400, carton_d=450, carton_h=204, carton_wall=26, liner_w=1110, liner_d=1140, web_h=50, web_d=320, lip_h=18, lip_z=40, rear_y=585):
    solid = s3d.loft("middle_bundle",
        s3d.at(s3d.rect(w=w-10, d=d+14, r=r), z=0),
        s3d.at(s3d.rect(w=w, d=d-15, r=r), z=42),
        s3d.at(s3d.rect(w=w, d=d-34, r=r), z=88),
        s3d.at(s3d.rect(w=w, d=d-52, r=r), z=135),
        s3d.at(s3d.rect(w=w-18, d=d-64, r=r), z=h))
    s3d.shell(solid, t=wall, open="start end")
    lip = s3d.extrude("projecting_lip", s3d.rect(w=w, d=d, r=r), h=lip_h)
    s3d.shell(lip, t=wall, open="top bottom")
    lip = s3d.at(lip, z=lip_z)
    s3d.join(solid, lip)
    carton = s3d.box("central_carton", w=carton_w, d=carton_d, h=carton_h)
    s3d.shell(carton, t=carton_wall, open="+Y bottom top")
    carton = s3d.at(carton, y=15)
    liner = s3d.shell(s3d.box("middle_liner", w=liner_w, d=liner_d, h=carton_h), t=wall, open="top bottom +X +Y")
    rear = s3d.at(s3d.box("rear_liner", w=liner_w, d=wall, h=carton_h), y=rear_y)
    back = s3d.at(s3d.box("carton_crosswall", w=carton_w, d=wall, h=web_h), y=carton_d/2+15-wall/2, z=carton_h-web_h)
    web = s3d.at(s3d.box("carton_web", w=wall, d=web_d, h=web_h), y=carton_d/2+15+web_d/2-wall, z=carton_h-web_h)
    band = s3d.at(s3d.box("recessed_band", w=carton_w, d=carton_wall, h=web_h), y=-liner_d/2+carton_wall/2, z=carton_h-web_h)
    for ob in (solid, carton, liner, rear, back, web, band):
        s3d.material(ob, kind="plastic", color="#b5a58a", roughness=0.75)
    upper = s3d.at(upper_tier(), z=197)
    return s3d.group("middle_tier", solid, carton, liner, rear, back, web, band, upper)


def upper_tier(w=1055, d=1086, h=244, r=10, wall=8, liner_w=1030, liner_d=1060, liner_h=220, liner_z=15):
    solid = s3d.loft("upper_bundle",
        s3d.at(s3d.rect(w=w+93, d=d+78, r=r), z=0),
        s3d.at(s3d.rect(w=w+69, d=d+48, r=r), z=43),
        s3d.at(s3d.rect(w=w+44, d=d+18, r=r), z=78),
        s3d.at(s3d.rect(w=w+14, d=d+5, r=r), z=125),
        s3d.at(s3d.rect(w=w, d=d, r=r), z=171),
        s3d.at(s3d.rect(w=w, d=d, r=r), z=h))
    s3d.shell(solid, t=wall, open="start")
    liner = s3d.shell(s3d.box("upper_liner", w=liner_w, d=liner_d, h=liner_h), t=wall, open="top bottom")
    liner = s3d.at(liner, z=liner_z)
    for ob in (solid, liner):
        s3d.material(ob, kind="plastic", color="#b5a58a", roughness=0.75)
    return s3d.group("upper_tier", solid, liner)
