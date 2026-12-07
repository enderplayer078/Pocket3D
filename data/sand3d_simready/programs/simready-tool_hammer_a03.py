import sand3d as s3d


def hammer():
    grip = s3d.at(handle(), x=24, y=-39, z=2.3)
    steel = s3d.at(head(), x=25.6, y=108.8, z=0.3)
    return s3d.assembly("hammer", grip, steel)


def handle(w=28, d=271, h=21, neck_w=24, neck_h=17, hole_d=9.5, hole_y=-22.5):
    shaft = s3d.loft("handle", s3d.station(z=0, w=w, d=h, n=2.5), s3d.station(z=d/4, w=w, d=h, n=2.5), s3d.station(z=d/2, w=w, d=h, n=2.5), s3d.station(z=d*3/4, w=neck_w, d=neck_h, n=2.5), s3d.station(z=d, w=neck_w+2, d=neck_h, n=2.5))
    shaft = s3d.fillet(shaft, r=2, edges="start")
    shaft = s3d.at(shaft, rx=-90, y=-d/2, z=h/2)
    shaft = s3d.hole(shaft, d=hole_d, on=(0, hole_y))
    s3d.material(shaft, "rubber", color="#383a3b")
    return s3d.group("handle", shaft)


def head(w=104.1, d=43, h=25.7, neck_t=20, strike_d=25, strike_l=14):
    neck = s3d.extrude("neck", s3d.poly([(-39, -4), s3d.spline([(-30,-3),(-22,-4),(-17,-10),(-13,-19)]), (11,-19), (13,-3), s3d.spline([(18,3),(27,2),(30,10)]), s3d.spline([(11,20),(-17,21),(-22,15),(-30,16)]),(-39,18)]), h=neck_t)
    neck = s3d.at(neck, z=(h-neck_t)/2)
    neck = s3d.fillet(neck, r=2, edges="top bottom")
    face = s3d.cylinder("striking_face", d=strike_d, h=strike_l)
    face = s3d.at(face, ry=90, x=-w/2, y=6, z=h/2)
    claw = s3d.loft("claw", s3d.station(z=0,w=neck_t,d=21), s3d.station(z=18,w=neck_t,d=15,y=-3), s3d.station(z=33,w=h,d=10,y=-14), s3d.station(z=40,w=h,d=3,y=-23))
    claw = s3d.at(claw, ry=90, x=12, y=10, z=h/2)
    slot = s3d.box("claw_split", w=38, d=d*2, h=4)
    slot = s3d.at(slot, x=45, z=h/2-2)
    claw = s3d.cut(claw, slot)
    steel = s3d.join(neck, face, claw)
    s3d.material(steel, "steel", color="#858789")
    return s3d.group("head", steel)
