import sand3d as s3d


def pear():
    body = s3d.at(fruit_body(), x=0, y=0, z=0)
    return s3d.assembly("pear", body)


def fruit_body(w=69, h=66, n=1.9):
    sections = [(-48, 9, 11, 15), (-38, 26, 25, 21), (-22, 45, 48, 28), (-6, 65, 63, 33), (5, w, h, h/2), (21, 62, 61, 34), (35, 41, 39, 36), (42, 20, 16, 37), (44.5, 1, 1, 37)]
    body = s3d.loft("fruit", *[s3d.station(z=-y, w=width, d=depth, x=-y/35, y=center, n=n) for y, width, depth, center in reversed(sections)])
    body = s3d.at(body, rx=90)
    s3d.material(body, "plastic", color="#b6a544", roughness=0.65)
    stem = s3d.at(stalk(), x=0, y=0, z=0)
    return s3d.group("fruit_body", body, stem)


def stalk(d=6):
    path = s3d.spline([(-4, -80.57, 3.5), (-4, -68, 7), (-3.5, -57, 11), (-2, -47, 15)])
    stem = s3d.wire("stem", path=path, d=d)
    s3d.material(stem, "walnut", color="#655035", roughness=0.8)
    return s3d.group("stalk", stem)
