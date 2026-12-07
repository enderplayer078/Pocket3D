import sand3d as s3d


def cabinet():
    body = s3d.at(cabinet_body(), x=-1)
    return s3d.assembly("cabinet", body)


def cabinet_body(w=372, d=528.4, h=2000, r=48, wall=16, shelf_t=6, shelf_pitch=325, shelf_base=350):
    case = s3d.extrude("case", s3d.rect(w=h, d=d, r=r), h=w)
    case = s3d.at(case, ry=90, x=-w/2, z=h/2)
    cavity = s3d.at(s3d.box("interior", w=w, d=d-2*wall, h=h-2*wall), x=wall, z=wall)
    case = s3d.cut(case, cavity)
    root = s3d.group("carcass", case)
    shelf = s3d.box("shelf", w=w-2*wall, d=d-wall, h=shelf_t)
    shelf = s3d.at(shelf, rx=-90)
    shelves = s3d.at(shelf, on=s3d.grid(nx=1, ny=5, py=shelf_pitch, on=s3d.local(root, x=-wall/2, z=shelf_base+2*shelf_pitch, rx=90)))
    s3d.material(case, "painted_metal", color="#dededb")
    s3d.material(shelves, "painted_metal", color="#dededb")
    upper = s3d.at(upper_door(), x=178.5, y=-4.5, z=1005)
    lower = s3d.at(lower_door(), x=178.5, y=-4.5, z=23)
    s3d.joint("joint_door_02_joint_00", upper, on=s3d.local(root, x=181, y=-257, z=1495), kind="revolute", axis="+Z", range=(-90, 0))
    s3d.joint("joint_door_01_joint_00", lower, on=s3d.local(root, x=181, y=-257, z=518), kind="revolute", axis="+Z", range=(-90, 0))
    return s3d.group("cabinet_body", root, shelves, upper, lower)


def upper_door(w=19, d=509, h=985, panel_t=13, corner=30, pull_y=180, pull_z=120, pull_h=135, pull_d=5):
    panel = s3d.extrude("upper_panel", s3d.rect(w=h, d=d, r=corner), h=panel_t)
    panel = s3d.at(panel, ry=90, x=-w/2, z=h/2)
    s3d.material(panel, "painted_metal", color="#dededb")
    pull = door_pull(w=w, panel_t=panel_t, y=pull_y, z=pull_z, h=pull_h, diameter=pull_d)
    s3d.material(pull, "brushed_steel", color="#a8a8a5")
    return s3d.group("upper_door", panel, pull)


def door_pull(w, panel_t, y, z, h, diameter):
    face = -w/2+panel_t
    outer = w/2-diameter/2
    return s3d.wire("pull", path=[(face-diameter/2, y, z), (outer, y, z), (outer, y, z+h), (face-diameter/2, y, z+h)], d=diameter, fillet=diameter/2)


def lower_door(w=19, d=509, h=976, panel_t=13, corner=30, pull_y=180, pull_z=740, pull_h=135, pull_d=5):
    panel = s3d.extrude("lower_panel", s3d.rect(w=h, d=d, r=corner), h=panel_t)
    panel = s3d.at(panel, ry=90, x=-w/2, z=h/2)
    s3d.material(panel, "painted_metal", color="#dededb")
    pull = lower_pull(w=w, panel_t=panel_t, y=pull_y, z=pull_z, h=pull_h, diameter=pull_d)
    s3d.material(pull, "brushed_steel", color="#a8a8a5")
    return s3d.group("lower_door", panel, pull)


def lower_pull(w, panel_t, y, z, h, diameter):
    face = -w/2+panel_t
    outer = w/2-diameter/2
    return s3d.wire("pull", path=[(face-diameter/2, y, z), (outer, y, z), (outer, y, z+h), (face-diameter/2, y, z+h)], d=diameter, fillet=diameter/2)
