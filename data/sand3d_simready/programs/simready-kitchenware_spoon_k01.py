import sand3d as s3d


def spoon():
    bowl_placed = s3d.at(bowl(), y=46)
    handle_placed = s3d.at(handle(), y=4, z=17)
    return s3d.assembly("spoon", bowl_placed, handle_placed)


def bowl(w=51.77, d=87.7, h=19.5, t=2.5):
    outer = s3d.loft("bowl", s3d.station(z=0, w=7, d=12), s3d.station(z=2, w=21, d=35), s3d.station(z=7, w=36, d=60), s3d.station(z=14, w=48, d=79), s3d.station(z=h, w=w, d=d))
    inner = s3d.loft("hollow", s3d.station(z=t, w=7, d=12), s3d.station(z=4, w=20, d=33), s3d.station(z=9, w=36, d=60), s3d.station(z=14, w=45, d=75), s3d.station(z=h, w=w-2, d=d-2), s3d.station(z=h+t, w=w+2, d=d+2))
    outer = s3d.cut(outer, inner)
    s3d.material(outer, "steel", color="#a6a6a6")
    return s3d.group("bowl_group", outer)


def handle(length=153.7, neck_w=6, neck_t=4, tip_w=19):
    solid = s3d.loft("handle", s3d.station(z=0, w=neck_w, d=neck_t), s3d.station(z=25, w=7.5, d=4.5, y=8), s3d.station(z=45, w=8, d=5, y=8), s3d.station(z=75, w=9, d=5, y=3), s3d.station(z=110, w=13, d=5, y=-6), s3d.station(z=140, w=tip_w, d=7, y=-12), s3d.station(z=length, w=1, d=4, y=-14))
    solid = s3d.at(solid, rx=90)
    s3d.material(solid, "steel", color="#a6a6a6")
    return s3d.group("handle_group", solid)
