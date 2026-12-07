import sand3d as s3d


def strut():
    base = s3d.at(main_body(), z=50)
    foot = s3d.at(bottom_mount(), y=1, z=3)
    reservoir = s3d.at(side_reservoir(), y=-76, z=159)
    seat = s3d.at(spring_seat(), z=334)
    return s3d.assembly('strut', base, foot, reservoir, seat)


def main_body(d=92, h=290, neck_d=73, shoulder=255, bottom_d=75, slope=33):
    body = s3d.revolve('housing', [(0,0),(bottom_d/2,0),(bottom_d/2,slope/2),(d/2,slope),(d/2,shoulder),(neck_d/2,shoulder),(neck_d/2,h),(0,h)])
    s3d.material(body, 'painted_metal', color='#44484b')
    return s3d.group('main_body', body)


def bottom_mount(w=52, d=97, h=74, collar_d=75, collar_h=22, t=5, pin_d=10):
    collar = s3d.at(s3d.cylinder('bottom_collar', d=collar_d, h=collar_h), z=h-collar_h)
    ears = s3d.tube('curved_ears', d=collar_d, d_in=collar_d-2*t, h=h-collar_h+2)
    ears = s3d.intersect(ears, s3d.box('ear_width', w=w, d=d, h=h))
    ears = s3d.cut(ears, s3d.box('fork_gap', w=w+2, d=w-4, h=h-collar_h))
    pin = s3d.at(s3d.cylinder('cross_pin', d=pin_d, h=d), y=d/2, z=h/3, rx=90)
    solid = s3d.join(collar, ears, pin)
    s3d.material(solid, 'steel', color='#62686b')
    return s3d.group('bottom_mount', solid)


def side_reservoir(d=57, h=250, offset=33, cap_d=60, cap_h=23, fitting_d=29, fitting_h=27, bridge_w=74, bridge_h=19, bridge_z=63, bridge_d=109):
    can = s3d.at(s3d.cylinder('reservoir', d=d, h=h-fitting_h), y=-offset, z=fitting_h)
    cap = s3d.at(s3d.cylinder('cap', d=cap_d, h=cap_h), y=-offset, z=h-cap_h)
    lower = s3d.at(s3d.cylinder('reservoir_base', d=cap_d, h=cap_h), y=-offset, z=fitting_h)
    fitting = s3d.at(s3d.cylinder('fitting', d=fitting_d, h=fitting_h+1), y=-offset)
    bridge = s3d.at(s3d.box('connecting_bracket', w=bridge_w, d=bridge_d, h=bridge_h), y=(bridge_d/2-offset-d/2), z=bridge_z)
    solid = s3d.join(can, cap, lower, fitting, bridge)
    s3d.material(solid, 'painted_metal', color='#4f5457')
    return s3d.group('side_reservoir', solid)


def spring_seat(d=73, h=184, lower_h=94, ring_d=99, ring_h=12, ridge_d=87, ridge_h=5, ridge_pitch=17):
    core = s3d.cylinder('neck', d=d, h=h-4)
    ring = s3d.at(s3d.cylinder('lower_spring_collar', d=ring_d, h=ring_h), z=lower_h+9)
    for level in range(4):
        ridge = s3d.at(s3d.cylinder('adjuster_ridge', d=ridge_d, h=ridge_h), z=lower_h+ring_h+level*ridge_pitch)
        core = s3d.join(core, ridge)
    lip = s3d.at(s3d.cylinder('spring_pan', d=ring_d, h=ridge_h), z=h-ridge_h)
    solid = s3d.join(core, ring, lip)
    s3d.material(solid, 'steel', color='#60666a')
    plate = s3d.at(neck_plate(), x=-1, y=8, z=7.5)
    rod = s3d.at(shaft(), z=165)
    coil = s3d.at(coil_spring(), z=166)
    cap = s3d.at(top_mount(), x=-0.8, y=-17, z=387.5)
    return s3d.group('spring_seat', solid, plate, rod, coil, cap)


def neck_plate(w=86, d=131, h=29, t=5, hole_d=15):
    plate = s3d.box('neck_bracket', w=w, d=d, h=t)
    wall = s3d.at(s3d.box('neck_flange', w=t, d=d, h=h), x=-w/2+t/2)
    solid = s3d.join(plate, wall)
    s3d.hole(solid, d=hole_d, on=s3d.bbox(solid, '-X').move(x=d/2-hole_d, y=h/2), depth=t*2)
    s3d.material(solid, 'steel', color='#62696d')
    return s3d.group('neck_plate', solid)


def shaft(d=34, h=292):
    rod = s3d.cylinder('piston_rod', d=d, h=h)
    s3d.material(rod, 'chrome', color='#999fa3')
    return s3d.group('shaft', rod)


def coil_spring(d=88, wire_d=10, pitch=33.4, h=234):
    spring = s3d.wire('spring', s3d.helix(d=d, pitch=pitch, h=h), d=wire_d)
    s3d.material(spring, 'painted_metal', color='#303538')
    return s3d.group('coil_spring', spring)


def top_mount(w=175, d=170, h=87, pan_d=98, pan_h=17, neck_d=73, plate_t=10, rim_t=2, neck_top=71):
    pan = s3d.at(s3d.cylinder('upper_spring_pan', d=pan_d, h=pan_h), x=0.8, y=17)
    neck = s3d.at(s3d.cylinder('upper_bushing', d=neck_d, h=neck_top), x=0.8, y=17, z=pan_h/2)
    outline = s3d.poly([(-w/2,-d/6),(-w*.44,-d*.28),(-w*.23,-d/2),(w*.23,-d/2),(w*.44,-d*.28),(w/2,-d/6),(w/2,d*.15),(w*.44,d*.28),(w*.17,d/2),(-w*.17,d/2),(-w*.44,d*.28),(-w/2,d*.15)], fillet=rim_t*3)
    plate = s3d.at(s3d.extrude('top_plate', outline, h=plate_t), z=h-plate_t)
    rim = s3d.extrude('raised_rim', outline, h=rim_t)
    rim = s3d.pocket(rim, s3d.offset(outline, t=-rim_t), depth=rim_t, on=rim.face('top'))
    rim = s3d.at(rim, z=h-1)
    solid = s3d.join(pan, neck, plate, rim)
    s3d.material(solid, 'painted_metal', color='#555b5f')
    return s3d.group('top_mount', solid)
