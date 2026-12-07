import sand3d as s3d


def candlestick():
    base = s3d.at(dish_base(), z=0)
    stem = s3d.at(tapered_stem(), z=64)
    return s3d.assembly("candlestick", base, stem)


def dish_base(h=68, rim=81.55):
    profile = s3d.poly([(0,0),(70,0),(rim,9),(rim,10),(77,10),(59,3),(35,1),(21,30),(24,37),(21,42),(20,49),(16,55),(22,63),(20,h),(0,h)])
    solid = s3d.revolve("dished_foot", profile)
    s3d.material(solid, "brass", color="#89754b")
    return s3d.group("dish_base", solid)


def tapered_stem(h=124):
    profile = s3d.poly([(0,0),(20,0),s3d.spline([(20,0),(24,18),(24,29),(21,53),(17,82),(13,115),(16,h)]),(0,h)])
    solid = s3d.revolve("bulb_stem", profile)
    s3d.material(solid, "brass", color="#89754b")
    collar = s3d.at(ringed_collar(), z=120)
    return s3d.group("tapered_stem", solid, collar)


def ringed_collar(h=51, root_r=20, barrel_r=29, groove_r=26, bead_r=30, middle_r=28, recess_r=24, disk_r=36, lip_r=35, seat_r=17, barrel_z=7, shoulder_z=13, groove_z=20, bead_z=23, valley_z=27, middle_z=31, recess_z=35, ridge_z=39, disk_start=42, lip_z=47, disk_z=49, rounding=1, candle_z=48):
    profile = s3d.poly([(0,0),(root_r,0),(barrel_r,barrel_z),(barrel_r,shoulder_z),(groove_r,groove_z),(bead_r,bead_z),(groove_r,valley_z),(middle_r,middle_z),(recess_r,recess_z),(groove_r,ridge_z),(recess_r,disk_start),(lip_r,lip_z),(disk_r,disk_z),(seat_r,h),(0,h)], fillet=rounding)
    solid = s3d.revolve("collar_and_disk", profile)
    s3d.material(solid, "brass", color="#89754b")
    wax = s3d.at(candle(), z=candle_z)
    return s3d.group("ringed_collar", solid, wax)


def candle(d=32, h=70, wick_d=2, wick_h=10):
    wax = s3d.cylinder("wax", d=d, h=h)
    s3d.fillet(wax, r=2, edges="top")
    s3d.hole(wax, d=22, depth=2, on=wax.face("top"))
    wick = s3d.at(s3d.cylinder("wick", d=wick_d, h=wick_h), z=h-2)
    s3d.material(wax, "plastic", color="#e9dfc5")
    s3d.material(wick, "fabric", color="#332a20")
    return s3d.group("candle", wax, wick)
