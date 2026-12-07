import sand3d as s3d


def spatula():
    grip = s3d.at(handle(), y=-34, z=0.5)
    loop = s3d.at(hanging_loop(), y=-133, z=3)
    shoulder = s3d.at(neck(), y=74, z=0.9)
    return s3d.assembly("spatula", grip, loop, shoulder)


def handle(w=22, d=184, h=9, swell=25, rise=4):
    solid = s3d.loft("grip", s3d.station(z=0, w=w, d=h, n=2.5), s3d.station(z=20, w=w, d=h, y=-rise/4, n=2.5), s3d.station(z=150, w=w, d=h, y=-rise, n=2.5), s3d.station(z=157, w=swell, d=h+1, y=-rise, n=2.5), s3d.station(z=170, w=swell, d=h+1, y=-rise, n=2.5), s3d.station(z=d, w=20, d=8, y=-rise, n=2.5))
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "brushed_steel", color="#999b9c")
    return s3d.group("handle", solid)


def hanging_loop(w=14, d=19, h=2):
    path = s3d.spline([(-w/2,d/2,0),(-w/2,-d/6,0),(0,-d/2,0),(w/2,-d/6,0),(w/2,d/2,0)])
    solid = s3d.wire("loop", path, d=h)
    solid = s3d.at(solid, z=h/2)
    s3d.material(solid, "steel", color="#a1a3a4")
    return s3d.group("hanging_loop", solid)


def neck(w=51, d=42, h=12, t=2.6):
    solid = s3d.loft("shoulders", s3d.station(z=0, w=19, d=t, y=0, n=4), s3d.station(z=12, w=20, d=t, y=0, n=4), s3d.station(z=24, w=29, d=t, y=1, n=4), s3d.station(z=31, w=39, d=t, y=2, n=4), s3d.station(z=d, w=w, d=t, y=7, n=4))
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h-t)
    s3d.material(solid, "brushed_steel", color="#999b9c")
    blade = s3d.at(slotted_head(), x=-0.3, y=60, z=-0.4)
    return s3d.group("neck", solid, blade)


def slotted_head(w=64.7, d=83, t=2.4, heel=51, slope=5, slot_l=44, slot_d=5, pitch=9, angle=28):
    outline = s3d.poly([(-heel/2,-d/2),(heel/2,-d/2),(w/2,d/2),(-w/2,d/2)])
    solid = s3d.extrude("blade", outline, h=t)
    for offset, length in [(-2,28),(-1,38),(0,slot_l),(1,38),(2,28)]:
        cutter = s3d.extrude("slot", s3d.slot(l=length, d=slot_d), h=t*3)
        cutter = s3d.at(cutter, y=offset*pitch, z=-t, rz=angle)
        solid = s3d.cut(solid, cutter)
    solid = s3d.at(solid, rx=slope, z=d/2*0.0872)
    s3d.material(solid, "brushed_steel", color="#999b9c")
    return s3d.group("slotted_head", solid)
