import sand3d as s3d


def spatula():
    blade_placed = s3d.at(blade(), x=0.7, y=39.5, z=0.3)
    handle_placed = s3d.at(handle(), x=0.7, y=-78, z=0.3)
    return s3d.assembly("spatula", blade_placed, handle_placed)


def blade(w=53.26, d=71.28, h=5.4, neck=14, shoulder=48, end_w=35, end_x=-9, n=1.5):
    solid = s3d.loft("blade", s3d.station(z=-d/2, w=neck, d=h, n=3), s3d.station(z=-d/2+8, w=28, d=h, n=2), s3d.station(z=-d/2+20, w=shoulder, d=h, x=-1, n=n), s3d.station(z=6, w=w, d=h, n=n), s3d.station(z=d/2-14, w=w-2, d=h-1, x=-1, n=n), s3d.station(z=d/2-5, w=46, d=2.6, x=-4, n=n), s3d.station(z=d/2, w=end_w, d=0.8, x=end_x, n=3))
    solid = s3d.at(solid, rx=-90, z=h/2)
    s3d.material(solid, "plastic", color="#555555", roughness=0.55)
    return s3d.group("blade_group", solid)


def handle(w=22, d=168.3, h=10.1, neck=13, hole_w=12, hole_l=27, hole_y=-60):
    solid = s3d.loft("handle", s3d.station(z=-d/2, w=1, d=1), s3d.station(z=-d/2+4, w=13, d=8), s3d.station(z=-d/2+16, w=19, d=h), s3d.station(z=-45, w=w, d=9.5), s3d.station(z=-20, w=19, d=9), s3d.station(z=20, w=13, d=8, n=2.4), s3d.station(z=55, w=12, d=6.5, n=3), s3d.station(z=d/2, w=neck, d=5.4, n=5))
    solid = s3d.at(solid, rx=-90, z=h/2)
    tool = s3d.at(s3d.extrude("oval_opening", s3d.ellipse(w=hole_w, d=hole_l), h=h*2), y=hole_y, z=-h/2)
    solid = s3d.cut(solid, tool)
    s3d.material(solid, "plastic", color="#555555", roughness=0.55)
    return s3d.group("handle_group", solid)
