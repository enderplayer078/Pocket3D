import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(h=264, neck_r=12, base_r=22, heel_r=29, heel_z=3, foot_r=32, foot_z=7, body_r=33, base_z=12, lower_z=40, waist_r=31.7, waist_z=90, upper_z=130, shoulder_r=34, shoulder_z=150, bend_r=33.5, bend_z=157, slope_r=31, slope_z=164, shoulder_mid_r=27, shoulder_mid_z=170, neck_base_r=23, neck_base_z=177, taper_r=21.5, taper_z=185, lip_z=260):
    profile = s3d.poly([(0, 0), (base_r, 0), (heel_r, heel_z), (foot_r, foot_z), (body_r, base_z), (body_r, lower_z), (waist_r, waist_z), (body_r, upper_z), (shoulder_r, shoulder_z), (bend_r, bend_z), (slope_r, slope_z), (shoulder_mid_r, shoulder_mid_z), (neck_base_r, neck_base_z), (taper_r, taper_z), (neck_r, lip_z), (neck_r, h), (0, h)])
    body = s3d.revolve("glass_body", profile)
    s3d.material(body, "glass", color="#344a22", roughness=0.25)
    lip = s3d.at(mouth_lip(), z=lip_z)
    return s3d.group("bottle_body", body, lip)


def mouth_lip(d=28, h=16.4, rounding=2, recess_d=21, recess_depth=4):
    lip = s3d.cylinder("lip", d=d, h=h)
    lip = s3d.fillet(lip, r=rounding)
    lip = s3d.hole(lip, d=recess_d, depth=recess_depth, on=lip.face("top"))
    lip = s3d.fillet(lip, r=rounding / 2, edges="cut")
    s3d.material(lip, "glass", color="#344a22", roughness=0.25)
    return s3d.group("mouth_lip", lip)
