import sand3d as s3d


def hammer():
    grip = s3d.at(handle(), x=1, y=-16.5, z=2.5)
    head = s3d.at(claw_head(), x=-10.4, y=131.2, z=0.5)
    return s3d.assembly("hammer", grip, head)


def handle(w=28, d=271.5, h=21, hole_d=10, hole_y=-22.5):
    solid = s3d.loft("handle", s3d.station(z=0, w=w, d=h, n=2.5), s3d.station(z=65, w=w, d=h, n=2.5), s3d.station(z=130, w=w, d=h, n=2.5), s3d.station(z=210, w=23, d=18, n=2.5), s3d.station(z=d, w=24, d=18, n=2.5))
    solid = s3d.at(solid, y=-d/2, z=h/2, rx=-90)
    s3d.hole(solid, d=hole_d, on=(1,hole_y))
    s3d.material(solid, "rubber", color="#343434")
    return s3d.group("handle_group", solid)


def claw_head(w=83.2, d=42, h=25.7, thick=20, slit=5):
    outline = s3d.poly([(24,-18),(27,-7),s3d.spline([(27,-7),(32,-3),(41,0)]),(41,13),(32,14),(28,20),s3d.spline([(28,20),(3,20),(-14,14),(-29,2),(-41.6,-16)]),s3d.spline([(-41.6,-16),(-25,-4),(-15,2),(-7,3),(-3,-1)]),(-2,-18)])
    solid = s3d.extrude("head", outline, h=thick)
    solid = s3d.at(solid, z=(h-thick)/2)
    tool = s3d.at(s3d.box("fork_gap", w=w, d=d*2, h=slit), x=-w/2-18, z=(h-slit)/2)
    s3d.cut(solid, tool)
    s3d.material(solid, "steel", color="#888b8d")
    end = s3d.at(striking_end(), x=47.5, y=5.8)
    return s3d.group("claw_head_group", solid, end)


def striking_end(w=30, d=26, h=25.7):
    solid = s3d.revolve("striker", s3d.poly([(0,0),(9,0),(8,8),(11,15),(h/2,19),(h/2,w),(0,w)]))
    solid = s3d.at(solid, x=-w/2, z=h/2, ry=90)
    s3d.material(solid, "steel", color="#888b8d")
    return s3d.group("striking_end_group", solid)
