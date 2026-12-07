import sand3d as s3d


def roller_cabinet():
    root = s3d.at(cabinet_drum_a02(), x=0, y=0, z=0)
    return s3d.assembly("roller_cabinet", root)


def cabinet_drum_a02(w=864, d=865, h=1651, t=40, floor=75, rail_w=30, rail_h=50, rail_x=364, rail_d=740, shelf_d=400, shelf_z=1340, shelf_t=30):
    case = s3d.box("case", w=w, d=d, h=h)
    cavity = s3d.at(s3d.box("cavity", w=w-2*t, d=d, h=h-floor-t), y=-t, z=floor)
    case = s3d.cut(case, cavity)
    rail = s3d.at(s3d.box("rail", w=rail_w, d=rail_d, h=rail_h), x=rail_x, z=floor-1)
    twin = s3d.transform(s3d.copy(rail), mirror="x")
    shelf = s3d.at(s3d.box("shelf", w=w-2*t+2, d=shelf_d, h=shelf_t), y=d/2-t-shelf_d/2, z=shelf_z)
    case = s3d.join(case, rail, twin, shelf)
    s3d.material(case, "painted_metal", color="#777d80")
    r1 = s3d.at(roller1_a01(), y=-297, z=108.5)
    s3d.joint("joint_sm_roller1_a01_joint_00", r1, s3d.local(case, 0, -297, 135), kind="continuous", axis="+X")
    a = s3d.at(door1_a01(), x=197.5, y=-423.5, z=75)
    s3d.joint("joint_sm_door1_a01_joint_00", a, s3d.local(case, 387, -430, 843), kind="revolute", axis="+X", range=(0,110))
    r3 = s3d.at(roller3_a01(), y=8, z=108.5)
    s3d.joint("joint_sm_roller3_a01_joint_00", r3, s3d.local(case, 0, 8, 135), kind="continuous", axis="+X")
    r2 = s3d.at(roller2_a01(), y=-144, z=108.5)
    s3d.joint("joint_sm_roller2_a01_joint_00", r2, s3d.local(case, 0, -144, 135), kind="continuous", axis="+X")
    r5 = s3d.at(roller5_a01(), y=313, z=108.5)
    s3d.joint("joint_sm_roller5_a01_joint_00", r5, s3d.local(case, 0, 313, 135), kind="continuous", axis="+X")
    b = s3d.at(door2_a01(), x=-184, y=-417, z=75)
    s3d.joint("joint_sm_door2_a01_joint_00", b, s3d.local(case, -386, -430, 805), kind="revolute", axis="+X", range=(-115,0))
    r4 = s3d.at(roller4_a01(), y=160, z=108.5)
    s3d.joint("joint_sm_roller4_a01_joint_00", r4, s3d.local(case, 0, 160, 135), kind="continuous", axis="+X")
    return s3d.group("cabinet_drum_a02", case, r1, a, r3, r2, r5, b, r4)


def roller1_a01(w=698, d=53):
    ob = s3d.at(s3d.cylinder("roller", d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(ob, "steel", color="#999da0")
    return s3d.group("roller1_a01", ob)


def door1_a01(w=393, d=30, h=1560, pull_w=65, pull_h=68, pull_d=15):
    ob = s3d.at(s3d.box("door", w=w, d=d, h=h), y=8.5)
    pull = s3d.at(s3d.box("pull", w=pull_w, d=pull_d, h=pull_h), x=-96.5, y=-d/2+8.5-pull_d/2+1, z=h/2-pull_h/2)
    ob = s3d.join(ob, pull)
    s3d.material(ob, "painted_metal", color="#777d80")
    return s3d.group("door1_a01", ob)


def roller3_a01(w=698, d=53):
    ob = s3d.at(s3d.cylinder("roller", d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(ob, "steel", color="#999da0")
    return s3d.group("roller3_a01", ob)


def roller2_a01(w=698, d=53):
    ob = s3d.at(s3d.cylinder("roller", d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(ob, "steel", color="#999da0")
    return s3d.group("roller2_a01", ob)


def roller5_a01(w=698, d=53):
    ob = s3d.at(s3d.cylinder("roller", d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(ob, "steel", color="#999da0")
    return s3d.group("roller5_a01", ob)


def door2_a01(w=418, d=30, h=1560, pull_w=30, pull_h=68, pull_d=5):
    ob = s3d.box("door", w=w, d=d, h=h)
    pull = s3d.at(s3d.box("pull", w=pull_w, d=pull_d, h=pull_h), x=w/2-pull_w, y=-d/2-pull_d/2+1, z=h/2-pull_h/2)
    ob = s3d.join(ob, pull)
    s3d.material(ob, "painted_metal", color="#777d80")
    return s3d.group("door2_a01", ob)


def roller4_a01(w=698, d=53):
    ob = s3d.at(s3d.cylinder("roller", d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(ob, "steel", color="#999da0")
    return s3d.group("roller4_a01", ob)
