import sand3d as s3d


def rounded_stone():
    placed = s3d.at(stone(), x=0, y=0, z=0)
    return s3d.assembly("rounded_stone", placed)


def stone(d=42.7):
    mass = s3d.sphere("stone", d=d)
    s3d.material(mass, kind="concrete", color="#808080")
    return s3d.group("stone_group", mass)
