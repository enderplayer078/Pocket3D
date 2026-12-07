import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=0, y=0, z=0)
    return s3d.assembly("bottle", body)


def bottle_body(d=86.82, h=279.8, t=3, body_h=121, shoulder_z=179, shoulder_d=44, neck_z=264, neck_d=26, lip_d=30, ring_z=268, lip_z=274, base_r=34, base_z=3):
    r = d / 2
    nr = neck_d / 2
    lr = lip_d / 2
    sr = shoulder_d / 2
    shoulder = [(r, body_h), (42, 139), (35, 160), (sr, shoulder_z)]
    outer = [(base_r, 0), (r-1, base_z), (r, 8), (r, body_h), s3d.spline(shoulder), (nr, neck_z), (nr, ring_z-2), (lr, ring_z), (nr, ring_z+2), (nr, lip_z-2), (lr, lip_z), (nr, h)]
    inner = [(nr-t/2, h), (nr-t, neck_z), (sr-t, shoulder_z), s3d.spline([(x-t, z) for x, z in reversed(shoulder)]), (r-t, 8), (base_r, base_z*2), (0, base_z*2), (0, base_z), (base_r-t*2, base_z)]
    skin = s3d.revolve("glass_bottle", s3d.poly(outer + inner))
    s3d.material(skin, "glass", color="#29432a")
    return s3d.group("bottle_body", skin)
