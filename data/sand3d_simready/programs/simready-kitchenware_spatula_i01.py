import sand3d as s3d


def spatula():
    blade = s3d.at(head(), y=-10, z=0.5)
    stem = s3d.at(shaft(), y=-34, z=4.5)
    return s3d.assembly("spatula", blade, stem)


def head(w=85, d=89, t=1.5, shoulder=24, neck=28, slot_l=74, slot_w=15, pitch=26, slope=6):
    blade = s3d.extrude("blade", s3d.poly([(-w/2,0),(w/2,0),(w/2,d),(-w/2,d)], fillet=5), h=t)
    cutter = s3d.extrude("slots", s3d.slot(l=slot_l, d=slot_w), h=t*4)
    cutters = s3d.at(cutter, on=s3d.grid(nx=3, px=pitch), y=d/2-3, z=-t, rz=90)
    blade = s3d.cut(blade, cutters)
    blade = s3d.at(blade, rx=slope)
    shoulder_solid = s3d.extrude("shoulders", s3d.poly([(-neck/2,-shoulder),(neck/2,-shoulder),(w/2,1),(-w/2,1)], fillet=2), h=t*2)
    shoulder_solid = s3d.at(shoulder_solid, rx=-9)
    blade = s3d.join(blade, shoulder_solid)
    s3d.material(blade, "steel", color="#b8bdc0", roughness=0.28)
    return s3d.group("head", blade)


def shaft(w=7, t=5, d=100, rise=6):
    solid = s3d.loft("stem", s3d.station(z=0,w=w,d=t,y=t/2,n=3), s3d.station(z=36,w=w,d=t,y=rise,n=3), s3d.station(z=60,w=w,d=t,y=rise+1,n=3), s3d.station(z=d,w=w,d=t,y=rise,n=3))
    solid = s3d.at(solid, rx=90)
    s3d.material(solid, "steel", color="#b8bdc0", roughness=0.28)
    grip_placed = s3d.at(grip(), y=-95, z=-4.4)
    return s3d.group("shaft", solid, grip_placed)


def grip(w=20, d=122, h=21):
    profile = s3d.poly([(0,0),(w/4,0),(w/2-2,2),(w/2-0.5,6),(w/2,14),(w/2-0.5,d-7),(w/2-1,d-3),(w/3,d),(0,d)], fillet=1)
    solid = s3d.revolve("handle", profile)
    solid = s3d.at(solid, rx=90, z=h/2)
    s3d.material(solid, "plastic", color="#292b2b", roughness=0.48)
    return s3d.group("grip", solid)
