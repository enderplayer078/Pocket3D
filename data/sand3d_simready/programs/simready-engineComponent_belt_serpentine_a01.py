import sand3d as s3d


def folded_band():
    band = s3d.at(outline_band(), x=0, y=0, z=-0.12)
    return s3d.assembly("folded_band", band)


def outline_band(h=20.3, t=2.6):
    toe = (-4,-313)
    return_start = (-77,-40)
    lobe = s3d.spline([toe,(78,-276),(113,-181),(113,-61),(94,-15),(51,-14),(-20,-42),(-78,-65),(-93,-53),return_start])
    sweep = s3d.spline([return_start,(0,-9),(47,54),(71,155),(51,252),(-10,305),(-80,245),(-130,70),(-144,-140),(-111,-268),toe])
    path = s3d.poly([lobe, sweep])
    band = s3d.extrude("band", s3d.offset(path, t=t), h=h)
    inside = s3d.extrude("interior", path, h=h+t)
    inside = s3d.at(inside, z=-t)
    s3d.cut(band, inside)
    s3d.material(band, "steel", color="#e6e6e6")
    return s3d.group("outline_band", band)
