import sand3d as s3d


def bin():
    body_placed = s3d.at(body(), z=0)
    collar_placed = s3d.at(collar(), z=633)
    return s3d.assembly("bin", body_placed, collar_placed)


def body(h=664, base_r=285, top_r=313, foot_r=250, foot_h=12, round_h=36):
    solid = s3d.revolve("body", [(0, foot_h), (foot_r, foot_h), (foot_r, 0), (base_r-foot_h, foot_h), (base_r, round_h), (top_r, h), (0, h)])
    s3d.material(solid, "plastic", color="#444945", roughness=0.7)
    return s3d.group("body_group", solid)


def collar(d=644, h=187, lower_d=624, transition=15):
    solid = s3d.revolve("collar", [(0, -20), (lower_d/2-2, -20), (lower_d/2, 0), (d/2, transition), (d/2, h), (0, h)])
    s3d.material(solid, "plastic", color="#444945", roughness=0.7)
    lid_placed = s3d.at(lid(), z=125)
    handles_placed = s3d.at(handles(), z=27)
    return s3d.group("collar_group", solid, lid_placed, handles_placed)


def lid(r=343, skirt=9):
    solid = s3d.revolve("lid", [(0, 73), (180, 75), (190, 72), (207, 60), (228, 59), (233, 64), (239, 60), (275, 52), (288, 59), (337, 59), (r, 52), (r, 0), (r-skirt, 0), (r-skirt, 22), (0, 22)])
    s3d.material(solid, "plastic", color="#444945", roughness=0.65)
    return s3d.group("lid_group", solid)


def handles(w=120, reach=377.5, mount=316, bottom=16, top=93, t=7, tab_w=92, tab_h=17):
    profile = s3d.poly([(mount, bottom), (reach, bottom), (reach, bottom+28), (mount+25, bottom+47), (mount+12, top), (mount, top)])
    plate = s3d.at(s3d.extrude("cheek", profile, h=t), x=-w/2, rx=90, rz=90)
    other = s3d.transform(s3d.copy(plate), mirror="x")
    bar = s3d.at(s3d.box("grip", w, t, 28), y=reach-t/2, z=bottom)
    tab = s3d.at(s3d.box("tab", tab_w, 52, tab_h), y=mount+13, z=top)
    loop = s3d.join(plate, other, bar, tab)
    twin = s3d.transform(s3d.copy(loop), mirror="y")
    s3d.material(loop, "plastic", color="#444945", roughness=0.65)
    s3d.material(twin, "plastic", color="#444945", roughness=0.65)
    return s3d.group("handles_group", loop, twin)
