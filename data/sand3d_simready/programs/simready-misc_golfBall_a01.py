import sand3d as s3d


def stone():
    body = s3d.at(rounded_stone(), x=0, y=0, z=0.01)
    return s3d.assembly("stone", body)


def rounded_stone(d=42.65):
    body = s3d.sphere("stone_body", d=d)
    s3d.material(body, kind="concrete", color="#808080")
    return s3d.group("rounded_stone", body)
