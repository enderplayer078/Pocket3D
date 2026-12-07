import sand3d as s3d


def egg():
    body = s3d.at(egg_body(), x=0, y=0, z=0)
    return s3d.assembly("egg", body)


def egg_body(w=59.56, d=80, h=59.56):
    profile = s3d.poly([(0, 0), s3d.spline([(0, 0), (9, 3), (15.5, 8), (23, 20), (28, 32), (w / 2, 45), (27.5, 57), (22, 68), (11, 77), (0, d)], tangents=((1, 0), (-1, 0))), (0, 0)])
    body = s3d.revolve("smooth_egg", profile)
    body = s3d.at(body, rx=-90, y=-d / 2, z=h / 2)
    s3d.material(body, "plastic", color="#e6d8b8", roughness=0.65)
    return s3d.group("egg_body", body)
