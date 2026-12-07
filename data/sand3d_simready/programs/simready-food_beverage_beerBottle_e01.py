import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(d=60, h=233, neck_d=20):
    r = d / 2
    nr = neck_d / 2
    outline = s3d.poly([(0, 0), (24, 0), s3d.spline([(24, 0), (28, 5), (r, 16), (r, 30)]), (r, 130), s3d.spline([(r, 130), (28, 143), (22.5, 152), (17, 162)]), (nr, 225), (nr, h), (0, h)])
    body = s3d.revolve("glass_bottle", profile=outline)
    s3d.material(body, kind="glass", color="#244b22", roughness=0.22)
    lid = s3d.at(cap(), z=229.5)
    return s3d.group("bottle_body", body, lid)


def cap(d=22, h=11, collar_d=20, collar_h=5):
    collar = s3d.cylinder("collar", d=collar_d, h=collar_h)
    lid = s3d.at(s3d.cylinder("cap_lid", d=d, h=h-collar_h), z=collar_h-1)
    s3d.fillet(lid, r=1, edges="all")
    rim = s3d.at(s3d.cylinder("cap_rim", d=d, h=2), z=collar_h-1)
    s3d.fillet(rim, r=0.5, edges="all")
    s3d.join(collar, lid, rim)
    s3d.material(collar, kind="aluminium", color="#b5b8b3", roughness=0.35)
    return s3d.group("cap", collar)
