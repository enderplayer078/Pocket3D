import sand3d as s3d


def ball():
    body = s3d.at(spherical_body(), x=0, y=0, z=0)
    return s3d.assembly("ball", body)


def spherical_body(d=42.7):
    body = s3d.sphere("body", d=d)
    s3d.material(body, kind="rubber", color="#808080")
    return s3d.group("spherical_body", body)
