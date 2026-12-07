import sand3d as s3d


def ball():
    placed = s3d.at(round_ball(), x=0.1071, y=-0.1275, z=0.065)
    return s3d.assembly("ball", placed)


def round_ball(diameter=35.96):
    solid = s3d.sphere("ball_surface", d=diameter)
    s3d.material(solid, kind="plastic", color="#808080", roughness=0.6)
    return s3d.group("round_ball", solid)
