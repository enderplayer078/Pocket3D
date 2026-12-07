import sand3d as s3d


def syringe():
    root = s3d.at(barrel(), x=-1.742, y=-21.5, z=0)
    return s3d.assembly("syringe", root)


def barrel(diameter=7, length=74.5, axis_h=5.3, collar_d=10.59, collar_l=2, wing_w=27.34, wing_h=6.6, wing_t=1.1, end_l=20):
    body = s3d.at(s3d.cylinder("barrel", d=diameter, h=length), y=-length/2, z=axis_h, rx=-90)
    collar = s3d.at(s3d.cylinder("collar", d=collar_d, h=collar_l), y=length/2-collar_l, z=axis_h, rx=-90)
    wings = s3d.at(s3d.extrude("wings", s3d.slot(l=wing_w, d=wing_h), h=wing_t), y=length/2, z=axis_h, rx=90)
    s3d.join(body, collar, wings)
    s3d.material(body, "plastic", color="#b9bdbe")
    slider = s3d.at(plunger(), y=55, z=1.3)
    s3d.joint("joint_batched_01_joint_00", slider, s3d.local(body, x=0, y=20.5, z=5), kind="prismatic", axis="-Y", range=(0,43.8))
    return s3d.group("barrel_group", body, slider)


def plunger(width=4.4, rib=1, length=54.8, disk_d=8, disk_t=1):
    vertical = s3d.at(s3d.box("vertical_rib", w=rib, d=length, h=width), z=(disk_d-width)/2)
    horizontal = s3d.at(s3d.box("horizontal_rib", w=width, d=length, h=rib), z=(disk_d-rib)/2)
    disk = s3d.at(s3d.cylinder("thumb_disk", d=disk_d, h=disk_t), y=length/2-disk_t, z=disk_d/2, rx=-90)
    s3d.join(vertical, horizontal, disk)
    s3d.material(vertical, "plastic", color="#b9bdbe")
    return s3d.group("plunger_group", vertical)
