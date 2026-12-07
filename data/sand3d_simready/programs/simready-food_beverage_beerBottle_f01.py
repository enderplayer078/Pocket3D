import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    lid = s3d.at(cap(), z=209)
    return s3d.assembly("bottle", body, lid)


def bottle_body(h=212, r=28, neck_r=12.5):
    outline = s3d.poly([(0, 3), (11, 2), (25, 0), s3d.spline([(25, 0), (27, 3), (r, 10), (r, 67), (27.5, 115), (27, 124), (25, 132), (18, 145), (16, 150), (14, 174), (neck_r, 203), (neck_r, h)]), (0, h)])
    body = s3d.revolve("glass_bottle", outline)
    s3d.material(body, "glass", color="#163d20", roughness=0.22)
    return s3d.group("bottle_body", body)


def cap(d=26, h=17.8, band_h=10, rim_d=25, rim_h=7.8, rounding=1):
    band = s3d.cylinder("lower_band", d=d, h=band_h)
    s3d.fillet(band, r=rounding, edges="all")
    rim = s3d.at(s3d.cylinder("cap_top", d=rim_d, h=rim_h+rounding), z=h-rim_h-rounding)
    s3d.fillet(rim, r=rounding, edges="all")
    cap_solid = s3d.join(band, rim)
    s3d.material(cap_solid, "painted_metal", color="#b59b54", roughness=0.3)
    return s3d.group("cap", cap_solid)
