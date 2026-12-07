import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=1.6)
    closure = s3d.at(cap(), x=0.3, z=205)
    return s3d.assembly("bottle", body, closure)


def bottle_body(h=208):
    outline = s3d.poly([(0, 0), (20, 0), s3d.spline([(20, 0), (25, 2), (28, 12), (29, 60), (28, 118), (26.5, 129), (22.5, 141), (15, 152), (14, 175), (13.5, 187), (11, h)]), (0, h)])
    body = s3d.revolve("glass_bottle", outline)
    s3d.material(body, kind="glass", color="#28452a", roughness=0.22)
    return s3d.group("bottle_body_group", body)


def cap(h=18.7, rim_d=26, drum_d=23.5, rim_h=9, bevel=1):
    rim = s3d.cylinder("cap_rim", d=rim_d, h=rim_h)
    s3d.fillet(rim, r=bevel)
    drum = s3d.at(s3d.cylinder("cap_drum", d=drum_d, h=h-rim_h+bevel), z=rim_h-bevel)
    s3d.fillet(drum, r=bevel)
    s3d.join(rim, drum)
    s3d.material(rim, kind="painted_metal", color="#b29a63", roughness=0.35)
    return s3d.group("cap_group", rim)
