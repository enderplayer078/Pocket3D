import sand3d as s3d


def worktable():
    top = s3d.at(tabletop(), y=-1, z=5.2)
    shelf = s3d.at(lower_shelf(), y=-1, z=-639.5)
    front = s3d.at(front_leg(), x=875.5, y=-326, z=-794.8)
    front_image = s3d.transform(s3d.copy(front), mirror="x")
    rear = s3d.at(rear_leg(), x=875.5, y=324, z=-794.8)
    rear_image = s3d.transform(s3d.copy(rear), mirror="x")
    return s3d.assembly("worktable", top, shelf, front, front_image, rear, rear_image)


def tabletop(w=1800, d=698.9, h=50, rim=42, top_t=12):
    slab = s3d.box("top", w=w, d=d, h=h)
    s3d.pocket(slab, s3d.rect(w=w-2*rim, d=d-2*rim), depth=h-top_t, on=slab.face("bottom"))
    s3d.material(slab, "brushed_steel", color="#999b9c")
    return s3d.group("tabletop", slab)


def lower_shelf(w=1787, d=614, h=39, t=3, top_t=5):
    tray = s3d.box("shelf", w=w, d=d, h=h)
    s3d.pocket(tray, s3d.rect(w=w-2*t, d=d-2*t), depth=h-top_t, on=tray.face("bottom"))
    s3d.material(tray, "brushed_steel", color="#999b9c")
    return s3d.group("lower_shelf", tray)


def front_leg(w=36, d=36, h=801, tip_h=33, tip_d=28):
    post = s3d.at(s3d.box("post", w=w, d=d, h=h-tip_h), z=tip_h)
    foot = s3d.cylinder("foot", d=tip_d, h=tip_h+1)
    s3d.join(post, foot)
    s3d.material(post, "brushed_steel", color="#898b8c")
    return s3d.group("front_leg", post)


def rear_leg(w=36, d=36, h=801, tip_h=33, tip_d=28):
    post = s3d.at(s3d.box("post", w=w, d=d, h=h-tip_h), z=tip_h)
    foot = s3d.cylinder("foot", d=tip_d, h=tip_h+1)
    s3d.join(post, foot)
    s3d.material(post, "brushed_steel", color="#898b8c")
    return s3d.group("rear_leg", post)
