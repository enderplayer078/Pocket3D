import sand3d as s3d


def ball():
    placed = s3d.at(sphere(), x=0, y=0, z=0)
    return s3d.assembly("ball", placed)


def sphere(diameter=38.04):
    solid = s3d.sphere("ball_surface", d=diameter)
    s3d.material(solid, kind="plastic", color="#808080", roughness=0.55)
    return s3d.group("sphere_group", solid)
