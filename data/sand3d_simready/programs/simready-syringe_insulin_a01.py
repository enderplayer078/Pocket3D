import sand3d as s3d


def syringe():
    root = s3d.at(shaft_and_grips(), x=-3.186, y=-6.955, z=0.456)
    return s3d.assembly("syringe", root)


def shaft_and_grips(w=22.24, h=11.84, center_y=-6.96, axis_z=5.92, shaft_d=6.3, shaft_start=-35, guard_y=24, guard_t=2, end_y=44.1, grip_start=-56.5, lip_start=-58, grip_d=7.1, lip_d=8.4, cap_d=11.5, cap_end_d=9.7, collar_l=3, groove_w=1, groove_count=8, bore_d=4, wall=1):
    # Axial measurements are relative to the assembly centre; small overlaps keep the skins joined.
    shaft = s3d.at(s3d.tube("shaft", d=shaft_d, d_in=bore_d, h=guard_y-shaft_start+guard_t), rx=-90, y=shaft_start-center_y, z=axis_z)
    grip = s3d.cone("narrow_grip", d=grip_d, d2=shaft_d+0.3, h=shaft_start-grip_start+0.2)
    groove = s3d.box("grip_groove", w=groove_w, d=groove_w, h=shaft_start-grip_start-collar_l)
    grooves = s3d.at(groove, on=s3d.ring(n=groove_count, r=grip_d/2))
    grip = s3d.cut(grip, grooves)
    grip = s3d.at(grip, rx=-90, y=grip_start-center_y, z=axis_z)
    collar = axial("collar", d=grip_d, length=collar_l, y=shaft_start-collar_l-center_y, z=axis_z)
    lip = axial("end_lip", d=lip_d, length=grip_start-lip_start+0.2, y=lip_start-center_y, z=axis_z)
    guard = s3d.at(s3d.extrude("guard", s3d.ellipse(w=w, d=h), h=guard_t), rx=-90, y=guard_y-center_y, z=axis_z)
    s3d.fillet(guard, r=0.45)
    cap = s3d.cone("cap", d=cap_d, d2=cap_end_d, h=end_y-guard_y-guard_t+0.2)
    cap = s3d.shell(cap, t=wall, open="bottom")
    cap = s3d.at(cap, rx=-90, y=guard_y+guard_t-0.2-center_y, z=axis_z)
    for solid in [shaft, grip, lip, guard, cap, collar]:
        s3d.material(solid, kind="plastic", color="#d7dce0")
    shell = s3d.group("fixed_shell", shaft, grip, lip, guard, cap, collar)
    plunger = s3d.at(sliding_plunger(), x=0.19, y=7.5-center_y, z=1.54)
    s3d.joint("joint_batcher_01_joint_00", plunger, s3d.local(shell, x=0.186, y=16.955, z=5.544), kind="prismatic", axis="-Y", range=(-50, 0))
    return s3d.group("shaft_and_grips", shell, plunger)


def axial(name, d, length, y, z):
    return s3d.at(s3d.cylinder(name, d=d, h=length), rx=-90, y=y, z=z)


def sliding_plunger(length=71, d=8, rod_d=2.6, ring_d=5, ring_t=1, ring_pitch=1.6, head_t=1):
    rod = axial("plunger_rod", d=rod_d, length=length-head_t/2, y=-length/2, z=d/2)
    head = axial("plunger_head", d=d, length=head_t, y=length/2-head_t, z=d/2)
    rings = []
    for i in range(4):
        rings.append(axial("piston_ring", d=ring_d, length=ring_t, y=-length/2+i*ring_pitch, z=d/2))
    piston = s3d.join(rod, head, rings)
    s3d.material(piston, kind="plastic", color="#c8ced3")
    return s3d.group("sliding_plunger", piston)
