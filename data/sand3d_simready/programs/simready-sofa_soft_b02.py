import sand3d as s3d


def sofa():
    base = s3d.at(seat_base(), x=-46.1, y=-20, z=292)
    a = s3d.at(arm(), x=-776.1, y=-15.9, z=272)
    ai = s3d.transform(s3d.copy(a), mirror="x", x=-92.2)
    back = s3d.at(back_panel(), x=-46.1, y=301, z=294)
    seat = s3d.at(seat_cushion(), x=-396.1, y=-90, z=294)
    image = s3d.transform(s3d.copy(seat), mirror="x", x=-92.2)
    return s3d.assembly("sofa", base, a, ai, back, seat, image)


def seat_base(w=1440, d=650, h=48):
    solid = s3d.box("foundation", w=w, d=d, h=h)
    s3d.fillet(solid, r=h/4)
    s3d.material(solid, "fabric", color="#77746f")
    return s3d.group("seat_base", solid)


def arm(w=190, d=717, h=456):
    profile = s3d.spline([(-20,0),(-31,40),(-34,h/2),(-24,h-20),(-10,h),(10,h-3),(70,h-30),(120,h-90),(150,h-160),(152,h-220),(135,h-260),(20,10)], closed=True)
    solid = s3d.at(s3d.extrude("arm_pad", profile, h=d, both=True), rx=90)
    limit = s3d.at(s3d.extrude("arm_plan", s3d.ellipse(w=w*2, d=d), h=h), x=-w/5)
    solid = s3d.intersect(solid, limit)
    s3d.material(solid, "fabric", color="#77746f")
    front = s3d.at(front_leg(), x=-1.9, y=-331.1, z=-272)
    rear = s3d.at(rear_leg(), x=-1.9, y=306.9, z=-272)
    return s3d.group("arm", solid, front, rear)


def front_leg(w=22, d=44, h=288):
    solid = s3d.loft("front_leg", s3d.station(z=0, w=w/2, d=d*0.65, n=4), s3d.station(z=h, w=w, d=d, x=5, y=8, n=4))
    s3d.material(solid, "brushed_steel", color="#565656")
    return s3d.group("front_leg", solid)


def rear_leg(w=22, d=44, h=288):
    solid = s3d.loft("rear_leg", s3d.station(z=0, w=w/2, d=d*0.65, n=4), s3d.station(z=h, w=w, d=d, x=5, y=-8, n=4))
    s3d.material(solid, "brushed_steel", color="#565656")
    return s3d.group("rear_leg", solid)


def back_panel(w=1430, d=60, h=434):
    solid = s3d.box("back", w=w, d=d, h=h)
    s3d.fillet(solid, r=15)
    s3d.material(solid, "fabric", color="#77746f")
    cushion = s3d.at(back_cushion(), x=-350, y=-50, z=170)
    image = s3d.transform(s3d.copy(cushion), mirror="x")
    return s3d.group("back_panel", solid, cushion, image)


def back_cushion(w=710, d=217, h=264, embed=170):
    profile = s3d.poly([(-120,-embed),(-120,0),s3d.spline([(-137,48),(-137,90),(-128,126),(-109,164),(-60,222),(12,h-6),(36,h),(65,h-9),(70,h-19)]),(80,-embed)])
    solid = s3d.at(s3d.extrude("back_pad", profile, h=w, both=True), rx=90, rz=90)
    limit = s3d.at(s3d.extrude("pad_rounding", s3d.superellipse(w=w+40, d=d*2, n=4), h=h+embed), y=80, z=-embed)
    solid = s3d.intersect(solid, limit)
    s3d.material(solid, "fabric", color="#77746f")
    return s3d.group("back_cushion", solid)


def seat_cushion(w=700, d=560, h=208, rear=420):
    side = s3d.poly([(-d/2+12,0), s3d.spline([(-d/2,35),(-d/2,100),(-d/2+30,155),(-d/3,h-20),(0,h),(d/3,h-15),(d/2,170)]), (rear,170),(rear,0)])
    solid = s3d.at(s3d.extrude("seat_depth", side, h=w, both=True), rx=90, rz=90)
    crown = s3d.poly([(-w/2,0),(-w/2,h-70),s3d.spline([(-w/3,h-35),(-w/8,h-2),(0,h),(w/3,h-15),(w/2,h-45)]),(w/2,0)])
    cross = s3d.at(s3d.extrude("seat_width", crown, h=rear*2, both=True), rx=90)
    solid = s3d.intersect(solid, cross)
    s3d.material(solid, "fabric", color="#77746f")
    return s3d.group("seat_cushion", solid)
