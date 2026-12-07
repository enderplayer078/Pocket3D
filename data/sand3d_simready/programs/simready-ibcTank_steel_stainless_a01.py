import sand3d as s3d


def container():
    base = s3d.at(body(), z=178)
    band = s3d.at(bottom_band(), z=179)
    foot = s3d.at(corner_foot(), x=506, y=459)
    foot_image = s3d.transform(s3d.copy(foot), mirror="x")
    other = s3d.at(opposite_foot(), x=506, y=-459)
    other_image = s3d.transform(s3d.copy(other), mirror="x")
    cover = s3d.at(lid(), z=1146)
    return s3d.assembly("container", base, band, foot, foot_image, other, other_image, cover)


def body(w=1218, d=1066, h=1016, r=78):
    solid = s3d.extrude("body", s3d.rect(w=w, d=d, r=r), h=h)
    s3d.material(solid, kind="plastic", color="#777b78", roughness=0.65)
    return s3d.group("body_group", solid)


def bottom_band(w=1220, d=1070, h=122, r=80, roll=55):
    solid = s3d.extrude("bottom_band", s3d.rect(w=w, d=d, r=r), h=h)
    solid = s3d.fillet(solid, r=roll, edges="bottom")
    s3d.material(solid, kind="plastic", color="#777b78", roughness=0.65)
    return s3d.group("bottom_band_group", solid)


def corner_foot(w=194, d=128, h=200, r=36):
    solid = s3d.extrude("foot", s3d.rect(w=w, d=d, r=r), h=h, taper=-1)
    solid = s3d.fillet(solid, r=6, edges="bottom")
    s3d.material(solid, kind="plastic", color="#666b68", roughness=0.7)
    return s3d.group("corner_foot_group", solid)


def opposite_foot(w=194, d=128, h=200, r=36):
    solid = s3d.extrude("foot", s3d.rect(w=w, d=d, r=r), h=h, taper=-1)
    solid = s3d.fillet(solid, r=6, edges="bottom")
    s3d.material(solid, kind="plastic", color="#666b68", roughness=0.7)
    return s3d.group("opposite_foot_group", solid)


def lid(w=1230, d=1078, h=82, r=82, roll=62, recess_d=590, recess_depth=8):
    solid = s3d.extrude("lid", s3d.rect(w=w, d=d, r=r), h=h)
    solid = s3d.fillet(solid, r=roll, edges="top")
    disk = s3d.at(s3d.cylinder("recess_floor", d=recess_d, h=recess_depth), z=h-1)
    ring = s3d.at(s3d.tube("outer_ring", d=recess_d, d_in=recess_d-30, h=30), z=h-1)
    inner = s3d.at(s3d.tube("inner_ring", d=510, d_in=480, h=24), z=h-1)
    center = s3d.at(s3d.cylinder("center", d=84, h=30), z=h-1)
    solid = s3d.join(solid, disk, ring, inner, center)
    s3d.material(solid, kind="plastic", color="#808480", roughness=0.6)
    tab = s3d.at(corner_tab(), x=516, y=437, z=51)
    image = s3d.transform(s3d.copy(tab), mirror="x")
    other = s3d.at(opposite_tab(), x=516, y=-437, z=51)
    other_image = s3d.transform(s3d.copy(other), mirror="x")
    return s3d.group("lid_group", solid, tab, image, other, other_image)


def corner_tab(w=233, d=239, h=100, t=6, r=55, slot_l=48, slot_d=22, flange=60):
    x = w/2-r
    y = d/2-r
    outline = s3d.poly([(-w/2,d/2),(x,d/2),s3d.arc(center=(x,y),r=r,start=90,end=0),(w/2,-d/2),(w/2-t,-d/2),(w/2-t,y),s3d.arc(center=(x,y),r=r-t,start=0,end=90),(-w/2,d/2-t)])
    solid = s3d.extrude("tab", outline, h=h)
    pad = s3d.at(s3d.box("flange", w=w/2, d=flange, h=t), x=-w/4, y=d/2-flange/2)
    second = s3d.at(s3d.box("flange", w=flange, d=d/2, h=t), x=w/2-flange/2, y=-d/4)
    solid = s3d.join(solid, pad, second)
    solid = s3d.pocket(solid, s3d.slot(l=slot_l,d=slot_d), depth=t*2, on=s3d.Frame(origin=(-w/4,d/2,h*0.65),normal=(0,1,0)))
    solid = s3d.pocket(solid, s3d.slot(l=slot_l,d=slot_d), depth=t*2, on=s3d.Frame(origin=(w/2,-d/4,h*0.65),normal=(1,0,0)))
    s3d.material(solid, kind="steel", color="#777c7b", roughness=0.4)
    return s3d.group("corner_tab_group", solid)


def opposite_tab(w=233, d=239, h=100, t=6, r=55, slot_l=48, slot_d=22):
    x = w/2-r
    y = d/2-r
    outline = s3d.poly([(-w/2,d/2),(x,d/2),s3d.arc(center=(x,y),r=r,start=90,end=0),(w/2,-d/2),(w/2-t,-d/2),(w/2-t,y),s3d.arc(center=(x,y),r=r-t,start=0,end=90),(-w/2,d/2-t)])
    solid = s3d.extrude("tab", outline, h=h)
    solid = s3d.pocket(solid, s3d.slot(l=slot_l,d=slot_d), depth=t*2, on=s3d.Frame(origin=(-w/4,d/2,h*0.65),normal=(0,1,0)))
    solid = s3d.pocket(solid, s3d.slot(l=slot_l,d=slot_d), depth=t*2, on=s3d.Frame(origin=(w/2,-d/4,h*0.65),normal=(1,0,0)))
    solid = s3d.transform(solid, mirror="y")
    s3d.material(solid, kind="steel", color="#777c7b", roughness=0.4)
    return s3d.group("opposite_tab_group", solid)
