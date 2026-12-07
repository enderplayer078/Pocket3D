import sand3d as s3d


def plunger():
    root = s3d.at(shaft_guard(), x=-3.78, y=-12.5, z=0.206)
    return s3d.assembly("plunger", root)


def shaft_guard(w=22.25, h=11.84, shaft_d=6.3, shaft_start=-40, shaft_end=36, guard_start=26.5, guard_t=2.5, sleeve_start=-61.18, sleeve_end=-38, sleeve_d=6.6, rim_d=8, rim_t=1.2, rib_d=1, neck_d=9, wall=1):
    axis = h / 2
    shaft = s3d.at(s3d.cylinder("shaft", d=shaft_d, h=guard_start-shaft_start+guard_t), rx=-90, y=shaft_start+12.5, z=axis)
    neck = s3d.at(s3d.tube("neck", d=neck_d, d_in=neck_d-2*wall, h=shaft_end-guard_start), rx=-90, y=guard_start+12.5, z=axis)
    s3d.join(shaft, neck)
    guard = s3d.at(s3d.extrude("guard", s3d.slot(l=w, d=h), h=guard_t), rx=-90, y=guard_start+12.5, z=axis)
    sleeve = s3d.cylinder("sleeve", d=sleeve_d, h=sleeve_end-sleeve_start)
    rim = s3d.cylinder("rim", d=rim_d, h=rim_t)
    ribs = s3d.at(s3d.cylinder("rib", d=rib_d, h=sleeve_end-sleeve_start-2*rim_t), on=s3d.ring(n=8, r=sleeve_d/2), z=rim_t)
    s3d.join(sleeve, rim, ribs)
    sleeve = s3d.at(sleeve, rx=-90, y=sleeve_start+12.5, z=axis)
    s3d.material(shaft, kind="plastic", color="#a6a6a6")
    s3d.material(guard, kind="plastic", color="#a6a6a6")
    s3d.material(sleeve, kind="plastic", color="#a6a6a6")
    grip = s3d.at(sliding_grip(), x=-0.22, y=19.5, z=-0.206)
    base = s3d.group("shaft_guard", shaft, guard, sleeve, grip)
    s3d.joint("joint_batcher_01_joint_00", grip, s3d.local(base, x=-0.22, y=2.5, z=5.794), kind="prismatic", axis="-Y", range=(-52, 0))
    return base


def sliding_grip(grip_d=12, tip_d=10, grip_start=29, grip_end=46.52, stem_d=2.7, stem_start=-33, collar_d=5, collar_t=1.2, collar_gap=5, axis_h=6, wall=1):
    grip = s3d.shell(s3d.cone("grip", d=grip_d, d2=tip_d, h=grip_end-grip_start), t=wall, open="bottom")
    grip = s3d.at(grip, rx=-90, y=grip_start-7, z=axis_h)
    stem = s3d.at(s3d.cylinder("stem", d=stem_d, h=grip_end-stem_start-wall/2), rx=-90, y=stem_start-7, z=axis_h)
    collar = s3d.at(s3d.cylinder("stem_cap", d=collar_d, h=collar_t), rx=-90, y=stem_start-7, z=axis_h)
    collar2 = s3d.at(s3d.copy(collar), y=stem_start-7+collar_gap)
    s3d.join(grip, stem, collar, collar2)
    s3d.material(grip, kind="plastic", color="#999999")
    return s3d.group("sliding_grip", grip)
