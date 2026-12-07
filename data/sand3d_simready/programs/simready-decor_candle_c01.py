import sand3d as s3d


def candlestick():
    base = s3d.at(pedestal(), z=0)
    holder = s3d.at(candle_holder(), z=103)
    return s3d.assembly("candlestick", base, holder)


def pedestal(r=47.75, h=106, stem_r=9):
    outline = s3d.poly([(0,0),(r-6,0),(r-1,1),(r,3),(r-1,5),(r-3,6),s3d.spline([(r-3,6),(32,11),(17,27),(10,44),(stem_r,53)]),(stem_r,62),(10,78),(8,86),(8,98),(11,h),(0,h)])
    solid = s3d.revolve("turned_foot", outline)
    s3d.material(solid, "brass", color="#92733e")
    return s3d.group("pedestal_group", solid)


def candle_holder(h=77, dish_r=29.5, socket_r=19.5, neck_r=10):
    outline = s3d.poly([(0,0),(neck_r,0),(11,3),(neck_r,10),(socket_r,42),(socket_r,63),(21,65),(28,70),(dish_r,72),(dish_r,74),(27,76),(18,h),(15,76),(0,76)])
    solid = s3d.revolve("cup_and_dish", outline)
    s3d.material(solid, "brass", color="#92733e")
    wax = s3d.at(candle(), z=74)
    return s3d.group("candle_holder_group", solid, wax)


def candle(d=27, h=72, top_z=65, slope=0.45, recess=1.3, wick_d=1.5, wick_h=11):
    solid = s3d.cylinder("wax", d=d, h=h)
    plane = s3d.Frame(origin=(0,0,top_z), normal=(0,slope,1))
    solid = s3d.split(solid, frame=plane, keep="below")
    s3d.pocket(solid, s3d.circle(d=d-2*recess), depth=recess, on=plane)
    wick = s3d.at(s3d.cylinder("wick", d=wick_d, h=wick_h), z=top_z-recess)
    s3d.material(solid, "plastic", color="#eee1bb", roughness=0.7)
    s3d.material(wick, "fabric", color="#332a22")
    return s3d.group("candle_group", solid, wick)
