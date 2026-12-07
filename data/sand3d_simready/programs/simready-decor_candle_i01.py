import sand3d as s3d


def candlestick():
    base = s3d.at(foot(), z=0)
    shaft = s3d.at(stem(), z=15)
    return s3d.assembly("candlestick", base, shaft)


def foot(d=59.72, h=17):
    solid = s3d.revolve("foot", s3d.poly([(0,0),(d/2,0),s3d.spline([(d/2,0),(26,4),(22,8),(12,13),(5,h)]),(0,h)]))
    s3d.material(solid, "brass", color="#a08039")
    return s3d.group("foot_group", solid)


def stem(h=112, knob_r=7, neck_r=4, belly_r=6, lower_knob_z=9, upper_knob_z=97, waist_z=20, shoulder_z=88):
    solid = s3d.revolve("stem", s3d.poly([(0,0),(belly_r-1,0),s3d.spline([(belly_r-1,0),(neck_r,neck_r),(knob_r,lower_knob_z),(knob_r,lower_knob_z+2),(neck_r-1,waist_z),(belly_r-1,35),(belly_r,59),(belly_r,77),(neck_r,shoulder_z),(belly_r,upper_knob_z-5),(knob_r,upper_knob_z),(knob_r,upper_knob_z+2),(neck_r,104),(neck_r,106),(knob_r,h)]),(0,h)]))
    s3d.material(solid, "brass", color="#a08039")
    dish_placed = s3d.at(dish(), z=109)
    return s3d.group("stem_group", solid, dish_placed)


def dish(h=20, d=41):
    solid = s3d.revolve("dish", s3d.poly([(0,0),(5,0),(7,2),(d/2,10),(18,12),(16,13),(14,17),(13,18),(12,17),(11,15),(8,15),(0,15)]))
    s3d.material(solid, "brass", color="#a08039")
    candle_placed = s3d.at(candle(), z=14)
    return s3d.group("dish_group", solid, candle_placed)


def candle(d=16, h=51, wick_h=5, wick_d=1):
    wax = s3d.cylinder("wax", d=d, h=h)
    s3d.fillet(wax, r=1, edges="top")
    s3d.material(wax, "plastic", color="#f1e6c8")
    wick = s3d.wire("wick", s3d.spline([(0,0,h-wick_d),(0,0,h+wick_h/2),(wick_d,0,h+wick_h)]), d=wick_d)
    s3d.material(wick, "fabric", color="#302820")
    return s3d.group("candle_group", wax, wick)
