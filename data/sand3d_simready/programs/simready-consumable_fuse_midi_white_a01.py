import sand3d as s3d


def drum_connector():
    body = s3d.at(drum(), z=0)
    tab = s3d.at(terminal_tab(), y=24.05, z=0.985)
    other = s3d.at(opposite_tab(), y=-24.05, z=0.985)
    return s3d.assembly("drum_connector", body, tab, other)


def drum(diameter=28.97, core_d=26.4, length=30, collar_length=8, edge=0.55):
    core = s3d.at(s3d.cylinder("core", d=core_d, h=length), y=length/2, z=diameter/2, rx=90)
    collar = s3d.cylinder("collar", d=diameter, h=collar_length)
    collar = s3d.fillet(collar, r=edge, edges="all")
    collar = s3d.at(collar, y=length/2, z=diameter/2, rx=90)
    other = s3d.at(s3d.copy(collar), y=-length/2+collar_length)
    core = s3d.join(core, collar, other)
    s3d.material(core, kind="rubber", color="#454545")
    return s3d.group("drum", core)


def terminal_tab(w=12, length=18.5, height=27, thickness=4.2, ridge_t=1.6, slot_l=5.2, slot_d=2.7, pitch=8, slot_center=1.35):
    plate = s3d.at(s3d.box("tab", w=w, d=length, h=thickness), z=(height-thickness)/2)
    frames = s3d.grid(nx=1, ny=2, py=pitch, on=plate.face("top")).move(y=slot_center)
    s3d.pocket(plate, s3d.slot(l=slot_l, d=slot_d), depth=thickness, on=[f.turn(rz=90) for f in frames])
    ridge = s3d.at(s3d.box("ridge", w=w, d=ridge_t, h=height), y=-length/2+ridge_t/2)
    plate = s3d.join(plate, ridge)
    s3d.material(plate, kind="steel", color="#808080")
    return s3d.group("terminal_tab", plate)


def opposite_tab(w=12, length=18.5, height=27, thickness=4.2, ridge_t=1.6, slot_l=5.2, slot_d=2.7, pitch=8, slot_center=1.35):
    plate = s3d.at(s3d.box("tab", w=w, d=length, h=thickness), z=(height-thickness)/2)
    frames = s3d.grid(nx=1, ny=2, py=pitch, on=plate.face("top")).move(y=-slot_center)
    s3d.pocket(plate, s3d.slot(l=slot_l, d=slot_d), depth=thickness, on=[f.turn(rz=90) for f in frames])
    ridge = s3d.at(s3d.box("ridge", w=w, d=ridge_t, h=height), y=length/2-ridge_t/2)
    plate = s3d.join(plate, ridge)
    s3d.material(plate, kind="steel", color="#808080")
    return s3d.group("opposite_tab", plate)