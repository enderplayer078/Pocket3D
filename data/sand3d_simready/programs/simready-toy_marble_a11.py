import sand3d as s3d


def ball():
    sphere_placed = s3d.at(sphere(), x=0.1071, y=-0.1275, z=0.03)
    return s3d.assembly("ball", sphere_placed)


def sphere(d=36):
    solid = s3d.sphere("sphere", d=d)
    s3d.material(solid, kind="rubber", color="#808080")
    return s3d.group("sphere_group", solid)
