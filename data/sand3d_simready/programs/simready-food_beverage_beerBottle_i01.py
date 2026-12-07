import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(r=30, h=208, base_r=25, base_h=6, shoulder_z=122, neck_z=160, neck_r=15, top_r=12.5):
    outline = s3d.poly([(0, 0), (base_r, 0), s3d.tangent_arc(to=(r, base_h)), (r, shoulder_z), s3d.spline([(r, shoulder_z), (29, 128), (27, 136), (24, 144), (17, 154), (neck_r, neck_z)], tangents=((0, 1), (-0.05, 1))), (top_r, h), (0, h)])
    glass = s3d.revolve("glass", outline)
    s3d.material(glass, kind="glass", color="#27482d", roughness=0.24)
    lid = s3d.at(cap(), z=207)
    return s3d.group("bottle_body", glass, lid)


def cap(d=28, h=19.9, band_h=10, rim_h=3, top_d=25):
    profile = s3d.poly([(0, 0), (d / 2 - 1, 0), (d / 2, 2), (d / 2, band_h), (d / 2 - 0.3, band_h), (d / 2 - 0.3, h - rim_h), (top_d / 2, h), (0, h)])
    lid = s3d.revolve("lid", profile)
    s3d.material(lid, kind="painted_metal", color="#30302b", roughness=0.35)
    return s3d.group("cap", lid)
