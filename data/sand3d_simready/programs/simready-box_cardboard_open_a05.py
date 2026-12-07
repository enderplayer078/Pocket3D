import sand3d as s3d


def tray():
    base = s3d.at(floor(), z=0)
    back = s3d.at(tall_wall(), y=244.7)
    front = s3d.at(low_wall(), y=-245.2)
    end = s3d.at(end_wall(), x=304.1)
    twin = s3d.transform(s3d.copy(end), mirror="x")
    return s3d.assembly("tray", base, back, front, end, twin)


def floor(w=610, d=505.3, h=4):
    solid = s3d.box("floor", w=w, d=d, h=h)
    s3d.material(solid, "plastic", color="#888888")
    return s3d.group("floor_group", solid)


def tall_wall(w=600, d=15, h=302.4):
    solid = s3d.box("tall_wall", w=w, d=d, h=h)
    s3d.fillet(solid, r=d/3, edges="top")
    s3d.material(solid, "plastic", color="#888888")
    return s3d.group("tall_wall_group", solid)


def low_wall(w=600, d=15, h=143):
    solid = s3d.box("low_wall", w=w, d=d, h=h)
    s3d.fillet(solid, r=d/3, edges="top")
    s3d.material(solid, "plastic", color="#888888")
    return s3d.group("low_wall_group", solid)


def end_wall(w=8, d=493, h=295, front_h=138, break_y=-119):
    outline = s3d.poly([(-d/2, 0), (d/2, 0), (d/2, h), (break_y, h), (-d/2, front_h)])
    solid = s3d.at(s3d.extrude("end_wall", outline, h=w), x=-w/2, rx=90, rz=90)
    s3d.material(solid, "plastic", color="#888888")
    return s3d.group("end_wall_group", solid)
