import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(h=216, cap_z=213, base_r=25, heel_r=27.5, heel_z=2, foot_r=28.5, foot_z=4, lower_r=29.5, lower_z=14, body_r=30.5, body_z=26, shoulder_start=98, shoulder_r=30.2, shoulder_z=110, upper_r=29, upper_z=122, slope_r=27.5, slope_z=129, mid_r=24.5, mid_z=137, high_r=22, high_z=143, neck_root_r=18, neck_root_z=154, neck_r=16.5, neck_z=169, tip_r=14, tip_z=199, mouth_r=13):
    profile = s3d.poly([(0, 0), (base_r, 0), (heel_r, heel_z), (foot_r, foot_z), (lower_r, lower_z), (body_r, body_z), (body_r, shoulder_start), (shoulder_r, shoulder_z), (upper_r, upper_z), (slope_r, slope_z), (mid_r, mid_z), (high_r, high_z), (neck_root_r, neck_root_z), (neck_r, neck_z), (tip_r, tip_z), (mouth_r, h), (0, h)])
    body = s3d.revolve("glass_bottle", profile)
    s3d.material(body, "glass", color="#253e20", roughness=0.22)
    closure = s3d.at(cap(), z=cap_z)
    return s3d.group("bottle_body", body, closure)


def cap(d=25, h=19.1, rounding=2, collar_d=27, collar_h=10, collar_round=0.7):
    closure = s3d.cylinder("closure", d=d, h=h)
    closure = s3d.fillet(closure, r=rounding, edges="top")
    collar = s3d.cylinder("collar", d=collar_d, h=collar_h)
    collar = s3d.fillet(collar, r=collar_round)
    closure = s3d.join(closure, collar)
    s3d.material(closure, "painted_metal", color="#b5aa7b", roughness=0.35)
    return s3d.group("cap", closure)
