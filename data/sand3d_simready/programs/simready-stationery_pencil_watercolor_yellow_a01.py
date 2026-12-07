import sand3d as s3d


def stylus():
    placed = s3d.at(shaft(), x=1.933, y=96.679, z=4.187)
    return s3d.assembly("stylus", placed)


def shaft(diameter=8.334, length=199.5, tip_length=13, rim=0.8, tip_radius=0.45):
    r = diameter / 2
    outline = s3d.poly([(0, 0), (r-rim, 0), s3d.arc(center=(r-rim, rim), r=rim, start=-90, end=0), (r, length-tip_length), (tip_radius, length-tip_radius), (0, length), (0, 0)])
    solid = s3d.revolve("shaft", outline)
    solid = s3d.at(solid, rx=90)
    s3d.material(solid, kind="plastic", color="#55565a", roughness=0.4)
    return s3d.group("shaft", solid)
