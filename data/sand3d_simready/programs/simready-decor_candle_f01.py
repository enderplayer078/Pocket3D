import sand3d as s3d


def candlestick():
    base_placed = s3d.at(base(), z=0)
    domed_foot_placed = s3d.at(domed_foot(), z=46)
    return s3d.assembly("candlestick", base_placed, domed_foot_placed)


def base(r=65.15, h=48, wall=5):
    profile = s3d.poly([(r-wall,0),(r,0),(r,12),(r-2,16),(21,43),(19,45),(19,h),(0,h),(0,41),(16,41),(r-wall-2,12),(r-wall,10)])
    solid = s3d.revolve("base", profile)
    s3d.material(solid, "brass", color="#9c793e")
    return s3d.group("base_group", solid)


def domed_foot(r=40.5, h=30):
    profile = s3d.poly([(0,0),(19,0),s3d.spline([(19,0),(20,4),(38,12),(r,14),(r,17),(30,22),(22,26),(9,29),(8,h)]),(0,h)])
    solid = s3d.revolve("domed_foot", profile)
    s3d.material(solid, "brass", color="#9c793e")
    stem_placed = s3d.at(stem(), z=28)
    return s3d.group("domed_foot_group", solid, stem_placed)


def stem(h=46, r=8):
    profile = s3d.poly([(0,0),(r,0),s3d.spline([(r,0),(r,3),(6,36),(7,41),(9,h)]),(0,h)])
    solid = s3d.revolve("stem", profile)
    s3d.material(solid, "brass", color="#9c793e")
    collar_placed = s3d.at(collar(), z=44)
    return s3d.group("stem_group", solid, collar_placed)


def collar(h=44, r=19):
    profile = s3d.poly([(0,0),(8,0),s3d.spline([(8,0),(9,4),(18,14),(r,16),(18,18),(13,22),(13,24),(17,28),(15,29),(10,32),(9,39),(10,h)]),(0,h)])
    solid = s3d.revolve("collar", profile)
    s3d.material(solid, "brass", color="#9c793e")
    candle_cup_placed = s3d.at(candle_cup(), z=39)
    return s3d.group("collar_group", solid, candle_cup_placed)


def candle_cup(h=88, r=17.5, rim=24):
    profile = s3d.poly([(0,0),(9,0),(10,3),(14,6),(13,8),(11,10),s3d.spline([(11,10),(16,16),(r,22),(r,81),(19,83),(23,85),(rim,86),(23,h)]),(0,h)])
    solid = s3d.revolve("candle_cup", profile)
    s3d.material(solid, "brass", color="#9c793e")
    candle_placed = s3d.at(candle(), z=83)
    return s3d.group("candle_cup_group", solid, candle_placed)


def candle(d=30.5, h=67, wick_d=1.5, wick_h=9):
    solid = s3d.cylinder("wax", d=d, h=h)
    s3d.fillet(solid, r=1, edges="top")
    s3d.material(solid, "plastic", color="#eee3bd", roughness=0.65)
    wick = s3d.at(s3d.cylinder("wick", d=wick_d, h=wick_h), z=h-1)
    s3d.material(wick, "rubber", color="#302a23")
    return s3d.group("candle_group", solid, wick)
