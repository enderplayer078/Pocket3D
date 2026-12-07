import sand3d as s3d


def bowl():
    body = s3d.at(bowl_body(), x=-0.1239, y=-0.5146, z=0.075)
    return s3d.assembly("bowl", body)


def bowl_body(w=71.94, d=71.03, h=33.31, top=31.6, slope=0.045):
    outline = s3d.poly([(0, 0), (5, 0), s3d.spline([(5, 0), (12, 1), (22.5, 5), (30.5, 12), (34.5, 19), (w / 2, 28), (w / 2, h + 1)], tangents=((1, 0), (0, 1))), (0, h + 1)])
    body = s3d.revolve("rounded_body", outline)
    body = s3d.scale(body, s=(1, d / w, 1))
    body = s3d.split(body, frame=s3d.Frame(origin=(0, 0, top), normal=(0, -slope, 1)), keep="below")
    s3d.material(body, kind="ceramic", color="#d8d2c5")
    return s3d.group("bowl_body", body)
