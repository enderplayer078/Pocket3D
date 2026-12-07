import sand3d as s3d


def wrench():
    shaft = s3d.at(handle(), y=0, z=5.3)
    jaw = s3d.at(open_head(), x=0.7, y=-109.8, z=1.3)
    ring = s3d.at(ring_head(), y=107.4, z=0.1)
    return s3d.assembly("wrench", shaft, jaw, ring)


def handle(w=25, h=7, end=99, waist=21, recess_w=18, recess_l=115, recess_depth=2):
    shaft = s3d.body("shaft", plan=[(-end, 34), (-80, waist), (0, w), (80, waist), (end, 29)], top=h, bottom=0, n=4)
    s3d.fillet(shaft, r=1)
    tool = s3d.loft("recess", s3d.station(z=h-recess_depth, w=recess_w/2, d=recess_l-15, n=4), s3d.station(z=h+recess_depth, w=recess_w+8, d=recess_l+15, n=4))
    lower = s3d.transform(s3d.copy(tool), mirror="z", z=h)
    s3d.cut(shaft, tool, lower)
    s3d.material(shaft, "chrome", color="#a3a5a6", roughness=0.28)
    return s3d.group("handle", shaft)


def open_head(w=46, d=47.1, h=15, notch_w=22, notch_l=60, notch_r=8, tilt=-20):
    head = s3d.extrude("jaws", s3d.ellipse(w=w, d=d), h=h)
    cutter = s3d.extrude("opening", s3d.rect(w=notch_w, d=notch_l, r=notch_r), h=h*2)
    cutter = s3d.at(cutter, x=-7, y=-27, z=-h/2, rz=tilt)
    s3d.cut(head, cutter)
    s3d.fillet(head, r=0.6, edges="top bottom")
    s3d.material(head, "chrome", color="#a3a5a6", roughness=0.28)
    return s3d.group("open_head", head)


def ring_head(d=37.3, h=17.46, bore=23, tooth_d=4, teeth=12, rim=30):
    ring = s3d.cylinder("box_end", d=d, h=h)
    s3d.hole(ring, d=bore)
    s3d.hole(ring, d=tooth_d, on=s3d.ring(n=teeth, r=bore/2))
    s3d.hole(ring, d=rim, depth=1, on=ring.face("top"))
    s3d.hole(ring, d=rim, depth=1, on=ring.face("bottom"))
    s3d.fillet(ring, r=0.5, edges="top bottom")
    s3d.material(ring, "chrome", color="#a3a5a6", roughness=0.28)
    return s3d.group("ring_head", ring)
