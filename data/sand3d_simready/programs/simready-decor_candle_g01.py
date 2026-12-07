import sand3d as s3d


def candlestick():
    stand = s3d.at(turned_stand(), z=0)
    dish = s3d.at(candle_dish(), z=209)
    return s3d.assembly('candlestick', stand, dish)


def turned_stand(foot_r=38, foot_h=6, flare_r=24, flare_h=14, ankle_r=16, ankle_h=21, bead_h=27, stem_r=12, stem_bottom=35, stem_top=55, shoulder_h=62, knop_r=23, knop_h=72, waist_h=84, waist_r=11, pear_bottom=102, pear_low=120, pear_high=136, neck_d=26, neck_z=170, neck_h=44, collar_d=37, collar_t=5, pitch=12):
    lower = s3d.spline([(foot_r,foot_h),(flare_r,flare_h),(ankle_r,ankle_h),(ankle_r,bead_h),(stem_r,stem_bottom),(stem_r,stem_top)])
    upper = s3d.spline([(stem_r,stem_top),(ankle_r,shoulder_h),(knop_r,knop_h),(stem_r,waist_h),(waist_r,pear_bottom),(flare_r,pear_low),(flare_r,pear_high),(neck_d/2,neck_z)])
    outline = s3d.poly([(0,0),(foot_r,0),(foot_r,foot_h),lower,upper,(0,neck_z)])
    body = s3d.revolve('turned_body', outline)
    neck = s3d.at(s3d.cylinder('neck', d=neck_d, h=neck_h), z=neck_z)
    collar = s3d.torus('collar', d=collar_d-collar_t, d_wire=collar_t)
    a = s3d.at(collar, z=neck_z+collar_t)
    b = s3d.at(s3d.copy(a), z=neck_z+collar_t+pitch)
    c = s3d.at(s3d.copy(a), z=neck_z+collar_t+pitch*2)
    s3d.join(body, neck, a, b, c)
    s3d.material(body, 'brass', color='#a58b50')
    return s3d.group('turned_stand', body)


def candle_dish(r=36, h=20, seat=15, inner=29, wall=5):
    dish = s3d.revolve('dish', s3d.poly([(0,0),(13,0),(r,h-wall*2),(r,h),(inner+1,h),(inner,seat),(0,seat)]))
    s3d.material(dish, 'brass', color='#a58b50')
    wax = s3d.at(candle(), z=seat-1)
    return s3d.group('candle_dish', dish, wax)


def candle(d=40, h=59, hollow=3, wick_d=1.8, wick_h=7):
    wax = s3d.cylinder('wax', d=d, h=h)
    bowl = s3d.at(s3d.sphere('top_hollow', d=d-hollow), z=h-hollow)
    s3d.cut(wax, bowl)
    s3d.fillet(wax, r=1, edges='top')
    s3d.material(wax, 'plastic', color='#eee4c9', roughness=0.65)
    wick = s3d.at(s3d.cylinder('wick', d=wick_d, h=wick_h), z=h-hollow)
    s3d.material(wick, 'rubber', color='#302820')
    return s3d.group('candle', wax, wick)
