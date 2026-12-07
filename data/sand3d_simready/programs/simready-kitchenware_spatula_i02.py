import sand3d as s3d


def spatula():
    head_placed = s3d.at(head(), y=20.5, z=0.2)
    shaft_placed = s3d.at(shaft(), y=-85, z=4)
    return s3d.assembly("spatula", head_placed, shaft_placed)


def head(w=85, d=116.6, h=11, t=1.6, shoulder=25, neck=28, slot_l=74, slot_d=15, pitch=26, slope=6.2):
    main_d = d - shoulder
    plate = s3d.extrude("plate", s3d.rect(w=w, d=main_d, r=4), h=t)
    slots = s3d.at(s3d.extrude("slots", s3d.slot(l=slot_l, d=slot_d), h=h*2), on=s3d.grid(nx=3, px=pitch), rz=90, z=-h/2)
    plate = s3d.cut(plate, slots)
    plate = s3d.at(plate, rx=slope, y=shoulder/2, z=(h-t)/2)
    shoulder_shape = s3d.poly([(-neck/2,-shoulder/2),(neck/2,-shoulder/2),(w/2,shoulder/2),(-w/2,shoulder/2)])
    root = s3d.extrude("shoulder", shoulder_shape, h=t*2)
    root = s3d.at(root, rx=-10, y=-main_d/2, z=shoulder/2*0.176)
    solid = s3d.join(plate, root)
    s3d.material(solid, "steel", color="#a4a6a8")
    return s3d.group("head_group", solid)


def shaft(w=8, d=100, h=12):
    path = s3d.spline([(0,-d/2,h*0.63),(0,0,h*0.6),(0,d*0.3,h*0.3),(0,d/2,h*0.08)])
    solid = s3d.sweep("shaft", s3d.ellipse(w=w, d=5), path=path)
    s3d.material(solid, "steel", color="#a4a6a8")
    grip_placed = s3d.at(grip(), y=-105.5, z=-3.9)
    return s3d.group("shaft_group", solid, grip_placed)


def grip(w=20, d=122, h=21.1):
    solid = s3d.cylinder("grip", d=w, h=d)
    solid = s3d.fillet(solid, r=w/3)
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "plastic", color="#454545")
    return s3d.group("grip_group", solid)