import sand3d as s3d


def closet():
    body = s3d.at(closet_01(), x=311.1, y=457.3)
    return s3d.assembly("closet", body)


def closet_01(w=622.2, d=914.6, h=2023, t=16, bottom=23, door_z=59, lip=37, front=595):
    case = s3d.at(s3d.box("case", w=w, d=d, h=h-bottom), z=bottom)
    cavity = s3d.at(s3d.box("interior", w=front-t, d=d-2*t, h=h-bottom-2*t), x=(front+t-w)/2, z=bottom+t)
    opening = s3d.at(s3d.box("opening", w=w-front+t, d=d-2*lip, h=h-lip-door_z), x=(front+w+t)/2-w/2, z=door_z)
    case = s3d.cut(case, cavity, opening)
    back = s3d.at(s3d.box("back_edge", w=t, d=d, h=bottom+t), x=(t-w)/2)
    case = s3d.join(case, back)
    s3d.material(case, "painted_metal", color="#858581")
    door2 = s3d.at(door_02(), x=294.4, y=210.7, z=door_z)
    door1 = s3d.at(door_01(), x=295.4, y=-210.3, z=door_z)
    root = s3d.group("closet_01", case, door2, door1)
    s3d.joint("joint_door_02_joint_00", door2, on=s3d.local(root, x=293, y=414, z=1022), kind="revolute", axis="+Z", range=(0,90))
    s3d.joint("joint_door_01_joint_00", door1, on=s3d.local(root, x=293, y=-414, z=1022), kind="revolute", axis="+Z", range=(-90,0))
    return root


def door_02(w=21, d=420, h=1927):
    panel = s3d.box("door_02", w=w, d=d, h=h)
    s3d.material(panel, "painted_metal", color="#858581")
    return s3d.group("door_02", panel)


def door_01(w=23, d=420, h=1927):
    panel = s3d.box("door_01", w=w, d=d, h=h)
    s3d.material(panel, "painted_metal", color="#858581")
    return s3d.group("door_01", panel)
