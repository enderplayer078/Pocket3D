import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(r=27.3, base_r=24, base_z=3, round_z=7, shoulder_z=126, shoulder_r=26, shoulder_mid=134, neck_r=19, neck_z=148, mouth_r=12.2, mouth_z=210, lip_r=13.5, lip_z=212, h=220):
    profile = s3d.poly([(0, base_z), (base_r, 0), s3d.spline([(base_r, 0), (r, base_z), (r, round_z)]), (r, shoulder_z), s3d.spline([(r, shoulder_z), (shoulder_r, shoulder_mid), (neck_r, neck_z)], tangents=((0, 1), (-1, 2))), (mouth_r, mouth_z), (lip_r, lip_z), (mouth_r, h), (0, h)])
    body = s3d.revolve("glass_bottle", profile)
    s3d.material(body, "glass", color="#28462b", roughness=0.24)
    cap = s3d.at(crown_cap(), z=219)
    return s3d.group("bottle_body", body, cap)


def crown_cap(r=13.5, top_r=11.7, h=9.1, skirt_h=5.5, crimp_d=1.4, crimp_h=2.5, teeth=21):
    profile = s3d.poly([(0, 0), (r, 0), (r, skirt_h), s3d.spline([(r, skirt_h), (r, h), (top_r, h)], tangents=((0, 1), (-1, 0))), (0, h)])
    cap = s3d.revolve("crown", profile)
    crimp = s3d.cone("crimp", d=crimp_d, h=crimp_h, d2=crimp_d / 2)
    crimps = s3d.at(crimp, on=s3d.ring(n=teeth, r=r))
    cap = s3d.join(cap, crimps)
    s3d.material(cap, "painted_metal", color="#b49b53", roughness=0.32)
    return s3d.group("crown_cap", cap)
