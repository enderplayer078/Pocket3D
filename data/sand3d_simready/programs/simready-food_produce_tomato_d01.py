import sand3d as s3d


def rounded_body():
    placed = s3d.at(body(), y=2.3, z=2)
    return s3d.assembly("rounded_body", placed)


def body(h=50.4, d_scale=1.01):
    curve = s3d.spline([(0, 0), (15, 1), (21, 4), (25, 9), (27.7, 16), (28.3, 23), (27, 31), (22.5, 39), (15, 46), (8, 49), (0, h)])
    mass = s3d.revolve("rounded_mass", s3d.poly([curve, (0, 0)]))
    mass = s3d.scale(mass, s=(1, d_scale, 1))
    s3d.material(mass, kind="plastic", color="#e6e6e6")
    tips = s3d.at(pointed_projections(), y=-2.3, z=-1.9)
    return s3d.group("body", mass, tips)


def pointed_projections(thickness=1.1, tip_w=0.3, tip_h=4):
    tip = s3d.loft("tip", s3d.station(z=0, w=tip_w, d=thickness, n=4), s3d.station(z=tip_h, w=5, d=thickness, x=-3, y=2, n=4))
    tip = s3d.at(tip, x=13, y=0)
    other = s3d.loft("other_tip", s3d.station(z=0, w=tip_w, d=thickness, n=4), s3d.station(z=5, w=4, d=thickness, x=3, y=2, n=4))
    other = s3d.at(other, x=-17, y=-6)
    back = s3d.loft("back_tip", s3d.station(z=0, w=tip_w, d=thickness, n=4), s3d.station(z=tip_h, w=4, d=thickness, y=-5, n=4))
    back = s3d.at(back, x=0, y=25, z=2)
    central = s3d.loft("central_tip", s3d.station(z=0, w=tip_w, d=thickness, n=4), s3d.station(z=tip_h, w=3, d=thickness, n=4))
    central = s3d.at(central, y=3)
    for ob in [tip, other, back, central]:
        s3d.material(ob, kind="plastic", color="#e6e6e6")
    return s3d.group("pointed_projections", tip, other, back, central)
