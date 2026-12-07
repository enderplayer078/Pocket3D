import sand3d as s3d


def egg():
    body = s3d.at(egg_body(), x=0, y=0, z=0)
    return s3d.assembly("egg", body)


def egg_body(w=59.56, d=80, h=59.56):
    outline = s3d.poly([(0, 0), s3d.spline([(0, 0), (13, 6), (21, 16), (25.5, 25), (28.5, 35), (w / 2, 45), (28.5, 55), (24, 64), (15.5, 74), (0, d)], tangents=((1, 0), (-1, 0))), (0, 0)])
    solid = s3d.revolve("smooth_shell", outline)
    solid = s3d.at(solid, rx=-90, y=-d / 2, z=h / 2)
    s3d.material(solid, "plastic", color="#e9d9b9", roughness=0.65)
    return s3d.group("egg_body", solid)
