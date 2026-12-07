import sand3d as s3d


def claw_hammer():
    handle_placed = s3d.at(handle(), x=23.5, y=-38.5, z=2.7)
    head_placed = s3d.at(head(), x=37, y=110.5, z=0.3)
    return s3d.assembly("claw_hammer", handle_placed, head_placed)


def handle(w=28, d=271, h=21, neck_w=25, neck_h=17, hole_d=10, hole_y=-22):
    solid = s3d.loft("handle", s3d.station(z=0,w=w,d=h,n=2.6), s3d.station(z=d*0.04,w=w,d=h,n=2.6), s3d.station(z=d*0.48,w=w,d=h,n=2.5), s3d.station(z=d*0.72,w=neck_w,d=neck_h+2,n=2.4), s3d.station(z=d,w=neck_w,d=neck_h,n=2.8))
    solid = s3d.at(solid, y=-d/2, z=h/2, rx=-90)
    solid = s3d.hole(solid, d=hole_d, on=s3d.Frame(origin=(0,hole_y,h),normal=(0,0,1)))
    s3d.material(solid, kind="rubber", color="#383838")
    return s3d.group("handle_group", solid)


def head(w=81, d=40.2, h=25.7, thick=20, slot_h=4):
    outline = s3d.poly([(-40,-5), s3d.spline([(-28,-6),(-25,-17),(-24,-20),(-1,-20),(2,-3),(7,1),(17,-2),(40,-18)]), s3d.spline([(36,-7),(22,8),(8,16),(-8,20),(-28,20),(-34,13),(-40,13)])])
    solid = s3d.at(s3d.extrude("sweeping_head", outline, h=thick), z=(h-thick)/2)
    slot = s3d.at(s3d.box("claw_slot",w=w/2,d=d*2,h=slot_h),x=w/2,z=(h-slot_h)/2)
    solid = s3d.cut(solid,slot)
    s3d.material(solid, kind="steel", color="#92969a")
    striking_end_placed = s3d.at(striking_end(), x=-49, y=4.5, z=0.1)
    return s3d.group("head_group", solid, striking_end_placed)


def striking_end(w=29.5, d=25, h=25.5, neck_d=17):
    solid = s3d.revolve("poll", s3d.poly([(0,0),(d/2,0),(d/2,w*0.43),(neck_d/2,w*0.74),(neck_d/2,w),(0,w)]))
    solid = s3d.at(solid, x=-w/2,z=h/2,ry=90)
    s3d.material(solid, kind="steel", color="#92969a")
    return s3d.group("striking_end_group", solid)
