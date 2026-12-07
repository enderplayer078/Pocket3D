import sand3d as s3d


def control_panel():
    base = s3d.at(panel(), x=8.59, y=1.49, z=0.03)
    return s3d.assembly("control_panel", base)


def panel(w=100, d=17, h=99.98, core_d=14, front_t=3.1, seam=0.3, split=50, upper_x=0, lower_x=25, recess_r=3, recess_w=1.5, recess_z=90):
    core = s3d.box("housing", w=w, d=core_d, h=h)
    core = s3d.at(core, y=-(d-core_d)/2)
    core = s3d.pocket(core, s3d.stroke(s3d.arc(center=(0, recess_z), r=recess_r, start=-100, end=100), t=recess_w), depth=recess_w, on=core.face("-Y"))
    front = s3d.at(s3d.box("front", w=w, d=front_t, h=h), y=(d-front_t)/2)
    horizontal = s3d.at(s3d.box("horizontal_seam", w=w+seam, d=seam, h=seam), y=d/2, z=split)
    top_split = s3d.at(s3d.box("upper_seam", w=seam, d=seam, h=h-split), x=upper_x, y=d/2, z=split)
    bottom_split = s3d.at(s3d.box("lower_seam", w=seam, d=seam, h=split), x=lower_x, y=d/2)
    front = s3d.cut(front, horizontal, top_split, bottom_split)
    s3d.material(core, "plastic", color="#555555")
    s3d.material(front, "plastic", color="#444444")
    button = s3d.at(rotary_button(), x=-24.59, y=8.51, z=54.97)
    parent = s3d.group("panel_group", core, front, button)
    s3d.joint("joint_button_01_joint_00", button, on=s3d.local(parent, x=-24.59, y=8.51, z=74.97), kind="continuous", axis="+Y")
    return parent


def rotary_button(diameter=41, depth=3.3, rim=0.6, hollow_d=10, hollow_z=7, wall=1):
    disk = s3d.cylinder("dial", d=diameter, h=depth)
    disk = s3d.fillet(disk, r=rim, edges="top")
    disk = s3d.shell(disk, t=wall, open="bottom")
    disk = s3d.at(disk, rx=-90, z=diameter/2)
    hollow = s3d.at(s3d.sphere("hollow", d=hollow_d), y=depth+hollow_d/3, z=hollow_z-hollow_d/2)
    disk = s3d.cut(disk, hollow)
    s3d.material(disk, "plastic", color="#484848")
    return s3d.group("rotary_button_group", disk)
