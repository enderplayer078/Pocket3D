import sand3d as s3d


def sofa():
    base = s3d.at(upholstered_base(), x=-57.3, y=-24.7, z=293)
    seat = s3d.at(seat_pad(), x=-1137.3, y=-76, z=293)
    seat_image = s3d.transform(s3d.copy(seat), mirror="x", x=-114.6)
    middle = s3d.at(middle_seat_pad(), x=-417.3, y=-76, z=293)
    middle_image = s3d.transform(s3d.copy(middle), mirror="x", x=-114.6)
    rear = s3d.at(back(), x=-57.3, y=267, z=293)
    arm = s3d.at(end_arm(), x=-1515.3, y=-24.7, z=293)
    arm_image = s3d.transform(s3d.copy(arm), mirror="x", x=-114.6)
    legs = s3d.at(end_legs(), x=-1528, y=-40, z=0)
    legs_image = s3d.transform(s3d.copy(legs), mirror="x", x=-114.6)
    support = s3d.at(middle_legs(), x=-45, y=-34, z=0)
    return s3d.assembly("sofa", base, seat, seat_image, middle, middle_image, rear, arm, arm_image, legs, legs_image, support)


def upholstered_base(w=2940, d=680, h=85, r=20):
    ob = s3d.box("foundation", w=w, d=d, h=h)
    ob = s3d.fillet(ob, r=r)
    s3d.material(ob, "fabric", color="#777b79")
    return s3d.group("upholstered_base", ob)


def seat_pad(w=735, d=590, h=210, front=-298, rear=292):
    ob = s3d.body("seat", plan=[(front,w-35),(front+18,w),(rear-25,w),(rear,w-20)], top=[(front,100),(front+20,145),(front+65,181),(front+155,h-8),(front+290,h),(rear,185)], bottom=0, n=5)
    s3d.material(ob, "fabric", color="#777b79")
    return s3d.group("seat_pad", ob)


def middle_seat_pad(w=735, d=590, h=212, front=-298, rear=292):
    ob = s3d.body("seat", plan=[(front,w-35),(front+18,w),(rear-25,w),(rear,w-20)], top=[(front,100),(front+20,145),(front+65,181),(front+155,h-8),(front+290,h),(rear,185)], bottom=0, n=5)
    s3d.material(ob, "fabric", color="#777b79")
    return s3d.group("middle_seat_pad", ob)


def back(w=2910, h=435, d=225, outer=60):
    profile = s3d.spline([(outer,0),(outer, h*0.55),(outer-10,h-18),(outer-28,h),(outer-65,h-5),(-75,h-50),(-140,h-135),(-164,h-195),(-155,h-230),(-135,0)], closed=True)
    ob = s3d.extrude("back", profile, h=w)
    ob = s3d.at(ob, x=-w/2, rx=90, rz=90)
    s3d.material(ob, "fabric", color="#777b79")
    return s3d.group("back", ob)


def end_arm(w=175, d=710, h=435, outer=-44):
    profile = s3d.spline([(outer,0),(outer-1,h*0.5),(outer+8,h-20),(outer+20,h),(outer+47,h-5),(outer+100,h-40),(outer+w-10,h-120),(outer+w,h-190),(outer+w-8,h-235),(outer+w-30,0)], closed=True)
    ob = s3d.extrude("arm", profile, h=d)
    ob = s3d.at(ob, y=d/2, rx=90)
    s3d.material(ob, "fabric", color="#777b79")
    return s3d.group("end_arm", ob)


def end_legs(w=16, pitch=639, h=302, depth=50):
    ob = s3d.box("leg", w=w, d=depth, h=h)
    ob = s3d.fillet(ob, r=w/5)
    s3d.material(ob, "brushed_steel", color="#9a9d9b")
    legs = s3d.at(ob, on=s3d.grid(nx=1, ny=2, py=pitch))
    return s3d.group("end_legs", legs)


def middle_legs(w=16, pitch=639, h=302, depth=50):
    ob = s3d.box("leg", w=w, d=depth, h=h)
    ob = s3d.fillet(ob, r=w/5)
    s3d.material(ob, "brushed_steel", color="#9a9d9b")
    legs = s3d.at(ob, on=s3d.grid(nx=1, ny=2, py=pitch))
    return s3d.group("middle_legs", legs)
