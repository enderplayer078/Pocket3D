import sand3d as s3d


def slotted_canister():
    body_placed = s3d.at(body(), x=0.7935, y=0.4034, z=0.01)
    lid_placed = s3d.at(lid(), x=0.7935, y=0.4034, z=98)
    return s3d.assembly("slotted_canister", body_placed, lid_placed)


def body(base_d=66, shoulder_d=82, h=100, band_h=14, wall=1.2, lower_d=69):
    foot = s3d.tube("foot_band", d=base_d, d_in=base_d-2*wall, h=band_h+wall)
    taper = s3d.at(s3d.cone("tapered_body", d=lower_d, d2=shoulder_d, h=h-band_h), z=band_h)
    solid = s3d.join(taper, foot)
    s3d.material(solid, "plastic", color="#33383b")
    return s3d.group("body_group", solid)


def lid(collar_d=86.72, collar_h=8, rim_d=77, h=24.6, recess_d=63, face_z=19, step_h=4, slot_offset=8, slot_angle=38, overlap=0.2):
    collar = s3d.cylinder("collar", d=collar_d, h=collar_h)
    crown = s3d.at(s3d.cylinder("crown", d=rim_d, h=h-collar_h), z=collar_h)
    solid = s3d.join(collar, crown)
    solid = s3d.pocket(solid, s3d.circle(d=recess_d), depth=h-face_z, on=solid.face("top"))
    profile = s3d.poly([(-slot_offset-step_h/2, -overlap), (recess_d/2+overlap, -overlap), (recess_d/2+overlap, step_h), (-slot_offset+step_h/2, step_h)])
    raised = s3d.extrude("slot_step", profile, h=recess_d+2*overlap, both=True)
    raised = s3d.at(raised, rx=90, rz=slot_angle+90, z=face_z)
    limit = s3d.at(s3d.cylinder("disk_limit", d=recess_d+2*overlap, h=step_h+overlap), z=face_z-overlap)
    raised = s3d.intersect(raised, limit)
    solid = s3d.join(solid, raised)
    s3d.material(solid, "plastic", color="#252a2d")
    return s3d.group("lid_group", solid)
