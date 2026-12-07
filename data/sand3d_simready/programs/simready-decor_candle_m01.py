import sand3d as s3d


def candlestick():
    base = s3d.at(tray(), y=-1)
    handle = s3d.at(loop_handle(), x=-2, y=109)
    stem = s3d.at(holder(), y=-1, z=31)
    return s3d.assembly("candlestick", base, handle, stem)


def tray(r=95.5, foot_r=37, foot_h=3, slope_r=55, shoulder_r=74, shoulder_h=14, rim_r=92, rim_h=18, lip_h=31, top_r=94, top_h=34, inner_r=85, inner_h=33, bowl_r=76, bowl_h=21, floor_r=72, floor_h=18, flat_r=53, flat_h=17, rise_r=43, rise_h=20, neck_r=25, neck_h=34, stem_r=21, stem_h=40):
    profile = [(0,0),(foot_r,0),(slope_r,foot_h),(shoulder_r,shoulder_h),(rim_r,rim_h),(r,lip_h),(top_r,top_h),(inner_r,inner_h),(bowl_r,bowl_h),(floor_r,floor_h),(flat_r,flat_h),(rise_r,rise_h),(neck_r,neck_h),(stem_r,stem_h),(0,stem_h)]
    solid = s3d.revolve("basin", profile)
    s3d.material(solid, "brass", color="#806336")
    return s3d.group("tray", solid)


def loop_handle(w=8, d=50, h=48):
    path = s3d.spline([(0,-d/2,h/2),(0,-d/3,h),(0,d/3,h),(0,d/2,h/2),(0,d/3,w/2),(0,-d/3,w/2)], loop=True)
    solid = s3d.wire("loop", path, d=w)
    s3d.material(solid, "brass", color="#806336")
    return s3d.group("loop_handle", solid)


def holder(base=31, stem_r=21, stem_h=64, collar_r=28, collar_h=70, waist_r=22, waist_h=78, ring_bottom=86, ring_h=91, ring_top=98, bulb_base=104, bulb_lower_r=34, bulb_lower_h=109, bulb_r=36, bulb_h=118, bulb_upper_r=32, bulb_upper_h=128, throat_r=23, throat_h=138, neck_r=24, neck_h=147, flare_r=30, flare_h=155, saucer_r=44, saucer_h=159, lip_h=164, inner_r=41, floor_h=161):
    profile = [(0,base),(stem_r,base),(stem_r,stem_h),(collar_r,collar_h),(waist_r,waist_h),(stem_r,ring_bottom),(collar_r,ring_h),(stem_r,ring_top),(waist_r,bulb_base),(bulb_lower_r,bulb_lower_h),(bulb_r,bulb_h),(bulb_upper_r,bulb_upper_h),(throat_r,throat_h),(neck_r,neck_h),(flare_r,flare_h),(saucer_r,saucer_h),(saucer_r,lip_h),(inner_r,floor_h),(0,floor_h)]
    solid = s3d.revolve("turned_holder", [(r,z-base) for r,z in profile])
    s3d.material(solid, "brass", color="#806336")
    candle_placed = s3d.at(candle(), y=1, z=127)
    return s3d.group("holder", solid, candle_placed)


def candle(w=62, d=60, h=188, wick_d=3, melt_d=80, melt_depth=4, ridge_w=13, ridge_d=9):
    solid = s3d.loft("wax", s3d.station(z=0,w=w,d=d), s3d.station(z=35,w=w-3,d=d-2), s3d.station(z=95,w=w+1,d=d+1), s3d.station(z=145,w=w,d=d), s3d.station(z=h-8,w=w-2,d=d-1), s3d.station(z=h,w=w-6,d=d-6))
    melt = s3d.at(s3d.sphere("melted_top", d=melt_d), x=-3, z=h-melt_depth)
    solid = s3d.cut(solid, melt)
    ridge = s3d.loft("wax_run", s3d.station(z=35,w=1,d=1,y=-d/2+2), s3d.station(z=95,w=ridge_w,d=ridge_d,y=-d/2+2), s3d.station(z=145,w=ridge_w,d=ridge_d,y=-d/2+2), s3d.station(z=h-8,w=1,d=1,y=-d/2+2))
    solid = s3d.join(solid, ridge)
    s3d.material(solid, "plastic", color="#eee2be", roughness=0.65)
    wick = s3d.wire("wick", [(0,0,h-melt_depth),(0,1,h+6),(-1,4,h+15)], d=wick_d)
    s3d.material(wick,"fabric",color="#30271d")
    return s3d.group("candle", solid, wick)
