import sand3d as s3d


def rounded_fruit():
    fruit = s3d.at(fruit_body(), x=-0.6, y=0.2, z=0.3)
    return s3d.assembly("rounded_fruit", fruit)


def fruit_body(w=71.3, h=66):
    outline = s3d.poly([(0, 0), s3d.spline([(0, 0), (13, 2), (25.5, 9), (31.5, 17), (w / 2, 33), (33.5, 45), (27, 57), (22.5, 61), (16, 65), (10, h), (5, 65), (0, 63)], tangents=((1, 0), (-1, 0)))])
    body = s3d.revolve("skin", outline)
    s3d.material(body, "plastic", color="#eb951b", roughness=0.65)
    return s3d.group("fruit_body", body)
