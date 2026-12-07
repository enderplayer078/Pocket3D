import sand3d as s3d


def stone():
    mass = s3d.at(rounded_mass(), x=0, y=0, z=0)
    return s3d.assembly("stone", mass)


def rounded_mass(w=80, n=2.1, tip_x=-4, tip_z=39, end_x=-2, end_z=30, shoulder_z=35, taper=0.04, groove_r=12, groove_depth=5):
    sections = [(-59, 1, 1, end_x, end_z), (-56, 26, 31, end_x, end_z), (-49, 44, 49, end_x, 31), (-30, 65, 69, -1, shoulder_z), (0, w, 74, 1, 38), (19, 76, 73, 3, 37), (36, 63, 63, 1, shoulder_z), (50, 41, 44, tip_x, shoulder_z), (58, 23, 22, tip_x, tip_z), (61, 1, 1, tip_x, tip_z)]
    shape = s3d.loft("stone_skin", *[s3d.station(z=-y, w=width, d=height, x=cx, y=center, n=n, taper=taper) for y,width,height,cx,center in reversed(sections)])
    shape = s3d.dent(shape, points=[(end_z,shoulder_z,-44)], r=groove_r, depth=groove_depth)
    shape = s3d.at(shape, rx=90)
    s3d.material(shape, "concrete", color="#e6e6e6")
    return s3d.group("rounded_mass", shape)
