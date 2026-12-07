import sand3d as s3d


def flute():
    base = s3d.at(foot(), z=0)
    stalk = s3d.at(stem(), z=10)
    return s3d.assembly("flute", base, stalk)


def foot(r=29.95, h=13):
    profile = s3d.poly([(0, 0.8), (r-2, 0), s3d.spline([(r-2, 0), (r, 1), (r-2, 2.5), (15, 6), (8, 9), (5, h)]), (0, h)])
    solid = s3d.revolve("foot", profile)
    s3d.material(solid, kind="glass", color="#e9f4f8")
    return s3d.group("foot_group", solid)


def stem(h=78, bottom_r=7, shaft_r=3.5, top_r=7):
    profile = s3d.poly([(0, 0), (bottom_r, 0), s3d.spline([(bottom_r, 0), (4.2, 6), (shaft_r, 20), (shaft_r, 50), (4.5, 70), (top_r, h)]), (0, h)])
    solid = s3d.revolve("stem", profile)
    s3d.material(solid, kind="glass", color="#e9f4f8")
    bowl_placed = s3d.at(bowl(), z=74)
    return s3d.group("stem_group", solid, bowl_placed)


def bowl(h=131.7, r=29.95, lip=1.2):
    profile = s3d.poly([(0, 0), (6, 0), s3d.spline([(6, 0), (12.5, 10), (24, 26), (29, 42), (r, 60), (28, 91), (26, h)]), (26-lip, h), s3d.spline([(26-lip, h), (24, 122), (27, 65), (26, 47), (22, 28), (12, 13), (5, 9)]), (0, 9)])
    solid = s3d.revolve("bowl", profile)
    s3d.material(solid, kind="glass", color="#e9f4f8")
    return s3d.group("bowl_group", solid)
