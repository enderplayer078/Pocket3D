import sand3d as s3d


def candlestick():
    foot = s3d.at(bell_foot(), z=0)
    stem = s3d.at(lower_stem(), z=54)
    return s3d.assembly('candlestick', foot, stem)


def bell_foot(h=56, lip_r=37.46):
    profile = s3d.poly([(0, 0), (33, 0), s3d.spline([(33, 0), (36, 2), (lip_r, 5), (35.5, 9), (27.5, 18), (21, 26), (18, 35), (17.3, 41), (19, 48), (18, 52), (14.5, h)]), (0, h)])
    solid = s3d.revolve('bell_foot', profile)
    s3d.material(solid, 'brass', color='#82765d')
    return s3d.group('bell_foot_group', solid)


def lower_stem(h=82, r=12.5):
    profile = s3d.poly([(0, 0), (16, 0), s3d.spline([(16, 0), (13, 4), (r, 8), (r, 65), (13, 77), (15.5, h)]), (0, h)])
    solid = s3d.revolve('lower_stem', profile)
    s3d.material(solid, 'brass', color='#82765d')
    swollen_collar_placed = s3d.at(swollen_collar(), z=79)
    return s3d.group('lower_stem_group', solid, swollen_collar_placed)


def swollen_collar(h=48, r=24.7):
    profile = s3d.poly([(0, 0), (14, 0), s3d.spline([(14, 0), (20, 9), (23, 14), (r, 25), (24, 32), (20, 44), (18, h)]), (0, h)])
    solid = s3d.revolve('swollen_collar', profile)
    s3d.material(solid, 'brass', color='#82765d')
    upper_shaft_placed = s3d.at(upper_shaft(), z=42)
    return s3d.group('swollen_collar_group', solid, upper_shaft_placed)


def upper_shaft(h=117, bottom_r=15, top_r=13):
    profile = s3d.poly([(0, 0), (bottom_r, 0), (top_r, h-2), s3d.tangent_arc(to=(top_r-2, h)), (0, h)])
    solid = s3d.revolve('upper_shaft', profile)
    s3d.material(solid, 'brass', color='#82765d')
    return s3d.group('upper_shaft_group', solid)
