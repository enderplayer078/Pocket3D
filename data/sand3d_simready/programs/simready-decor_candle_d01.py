import sand3d as s3d


def candlestick():
    bowl_placed = s3d.at(bowl(), z=0)
    stem_placed = s3d.at(stem(), z=18)
    return s3d.assembly("candlestick", bowl_placed, stem_placed)


def bowl(r=73.7, h=25, t=1.2):
    outline = s3d.poly([(0,0), (44,0), s3d.spline([(44,0), (53,6), (66,15), (r,h-t)]), (r,h), (r-t,h), s3d.spline([(r-t,h), (70,24), (62,15), (50,6), (41,t), (36,t), (22,7), (12,13), (8,18)]), (0,18)])
    solid = s3d.revolve("bowl", profile=outline)
    s3d.material(solid, "brass", color="#9c854c")
    return s3d.group("bowl_group", solid)


def stem(r=28, h=82):
    outline = s3d.poly([(0,0), (8,0), (8,14), s3d.spline([(8,14), (10,19), (17,27), (24,29), (27,32), (r,34), (r,36), (27,39), (20,45), (15,54)]), (15,71), (20,80), (22,h), (0,h)])
    solid = s3d.revolve("stem", profile=outline)
    s3d.material(solid, "brass", color="#9c854c")
    collar_placed = s3d.at(collar(), z=80)
    return s3d.group("stem_group", solid, collar_placed)


def collar(r=33.5, h=26):
    solid = s3d.revolve("collar", profile=[(0,0), (20,0), (26,6), (r,12), (r,13), (30,16), (24,21), (18,h), (0,h)])
    s3d.material(solid, "brass", color="#9c854c")
    upper_cylinder_placed = s3d.at(upper_cylinder(), z=16)
    return s3d.group("collar_group", solid, upper_cylinder_placed)


def upper_cylinder(r=29, h=85):
    solid = s3d.revolve("upper_cylinder", profile=[(0,0), (r,0), (18,10), (16,15), (15,23), (14,83), (13,h), (0,h)])
    s3d.material(solid, "brass", color="#9c854c")
    return s3d.group("upper_cylinder_group", solid)
