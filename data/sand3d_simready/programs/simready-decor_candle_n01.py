import sand3d as s3d


def candlestick():
    base_placed = s3d.at(base(), z=0)
    stem_placed = s3d.at(stem(), z=18)
    return s3d.assembly("candlestick", base_placed, stem_placed)


def base(r=76.2, h=19, lip=1):
    solid = s3d.revolve("domed_base", [(r,0),(r,lip),(72,8),(64,12),(52,16),(25,h),(0,h),(0,16),(33,16),(52,14),(62,10),(68,5),(71,lip)])
    s3d.material(solid, "brass", color="#a68a50")
    return s3d.group("base_group", solid)


def stem(h=145, foot_r=26, neck_r=8):
    solid = s3d.revolve("flared_stem", [(0,0),(22,0),(18,6),(25,13),(foot_r,16),(23,19),(14,36),(13,40),(11,58),(9,77),(neck_r,111),(11,128),(13,133),(24,h),(0,h)])
    s3d.material(solid, "brass", color="#a68a50")
    tray_placed = s3d.at(tray(), z=138)
    return s3d.group("stem_group", solid, tray_placed)


def tray(r=68, h=24, floor=10):
    solid = s3d.revolve("drip_tray", [(0,7),(43,8),(55,17),(65,18),(67,19),(r,21),(67,23),(66,h),(60,h),(57,21),(35,floor),(0,floor)])
    s3d.material(solid, "brass", color="#a68a50")
    candle_placed = s3d.at(candle(), z=floor-1)
    return s3d.group("tray_group", solid, candle_placed)


def candle(d=60, h=116, rounding=7, wick_d=2, wick_h=12):
    solid = s3d.cylinder("wax", d=d, h=h)
    s3d.fillet(solid, r=rounding, edges="top")
    s3d.material(solid, "wax" if False else "plastic", color="#eee4ca")
    wick = s3d.at(s3d.cylinder("wick", d=wick_d, h=wick_h), z=h-1)
    s3d.material(wick, "fabric", color="#332b25")
    return s3d.group("candle_group", solid, wick)
