import sand3d as s3d


def candlestick():
    foot = s3d.at(bell_foot(), z=0.3)
    stem = s3d.at(tapered_stem(), z=48)
    return s3d.assembly("candlestick", foot, stem)


def bell_foot(r=51, h=48):
    outline = s3d.poly([(0, 0), (r, 0), (r, 5), s3d.spline([(r, 5), (50, 7.5), (48, 9)]), (45, 9), (44, 8), (43, 9), (40, 9), (39, 8), (38, 9), s3d.spline([(38, 9), (34, 11), (24, 20), (19, 29), (16, 41), (13, 44), (7, h)]), (0, h)])
    solid = s3d.revolve("bell_foot", outline)
    s3d.material(solid, "brass", color="#88754f")
    return s3d.group("bell_foot_group", solid)


def tapered_stem(h=70, r=13):
    outline = s3d.poly([(0, 0), (7, 0), (8, 3), (8, 7), (10.5, 8), s3d.spline([(10.5, 8), (12.5, 13), (r, 16)]), (r, 24), (12.7, 24.5), (10, 55), s3d.spline([(10, 55), (12.8, 59), (11.5, 61), (10, 63)]), (11, h), (0, h)])
    solid = s3d.revolve("tapered_stem", outline)
    s3d.material(solid, "brass", color="#88754f")
    plate = s3d.at(candle_plate(), z=h-0.5)
    return s3d.group("tapered_stem_group", solid, plate)


def candle_plate(w=50, h=3):
    solid = s3d.cylinder("candle_plate", d=w, h=h)
    s3d.fillet(solid, r=h/3, edges="all")
    s3d.material(solid, "brass", color="#88754f")
    peg = s3d.at(upright_peg(), z=h-1)
    return s3d.group("candle_plate_group", solid, peg)


def upright_peg(r=6.5, h=36.6, collar=7.5):
    outline = s3d.poly([(0, 0), (collar, 0), (collar, 1.5), (7, 2), (7, 5), (r, 5.5), (r, h-1), (5.8, h), (0, h)])
    solid = s3d.revolve("upright_peg", outline)
    s3d.material(solid, "brass", color="#88754f")
    return s3d.group("upright_peg_group", solid)
