import sand3d as s3d


def egg():
    body = s3d.at(egg_body(), x=0, y=0, z=0)
    return s3d.assembly("egg", body)


def egg_body(w=59.56, d=80, h=59.57):
    profile = s3d.poly([(0, -d / 2), s3d.spline([(0, -d / 2), (9, -37), (20, -26), (26, -14), (28.5, -6), (w / 2, 5), (27.5, 17), (22, 28), (11, 37), (0, d / 2)]), (0, -d / 2)])
    solid = s3d.revolve("egg_shell", profile)
    solid = s3d.at(solid, rx=90, z=h / 2)
    solid = s3d.transform(solid, mirror="y")
    s3d.material(solid, kind="ceramic", color="#e9ddc5")
    return s3d.group("egg_body", solid)
