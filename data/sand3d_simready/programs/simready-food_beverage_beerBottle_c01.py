import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=0, y=0, z=0)
    return s3d.assembly("bottle", body)


def bottle_body(r=36.25, h=255.2, neck_r=15.5, lip_r=17):
    profile = [(0, 3), (22, 2), (32, 0), (35, 1), (r, 3), (r, 112), (35, 134), (32, 147), (28, 161), (21, 176), (19, 184), (neck_r, 220), (neck_r, 226), (16, 235), (neck_r, 248), (lip_r, 249), (lip_r, 253), (13, h), (0, h)]
    body = s3d.revolve("glass_bottle", profile)
    s3d.material(body, "glass", color="#163c21", roughness=0.22)
    return s3d.group("bottle_body", body)
