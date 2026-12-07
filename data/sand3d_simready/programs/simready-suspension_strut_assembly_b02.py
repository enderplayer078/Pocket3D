import sand3d as s3d


def coil_strut():
    a = s3d.at(shaft(), x=-65, y=0, z=21.2)
    b = s3d.at(coil_spring(), x=-66, y=-213, z=25.2)
    c = s3d.at(end_plate(), x=-67.08, y=-252, z=0.5)
    d = s3d.at(fork_bridge(), x=-62.5, y=187, z=31.2)
    e = s3d.at(side_mount(), x=-23, y=132, z=33.7)
    return s3d.assembly('coil_strut', a,b,c,d,e)


def shaft(axis=51, rod_d=39, rod_start=-233, rod_end=54, barrel_d=55, barrel_end=173, collar_d=102, collar_start=21, collar_end=43, core_d=55, core_start=-178, core_end=-40):
    rod = s3d.at(s3d.cylinder('rod', d=rod_d, h=rod_end-rod_start), y=rod_start, z=axis, rx=-90)
    barrel = s3d.at(s3d.cylinder('barrel', d=barrel_d, h=barrel_end-rod_end), y=rod_end, z=axis, rx=-90)
    core = s3d.at(s3d.cylinder('core', d=core_d, h=core_end-core_start), y=core_start, z=axis, rx=-90)
    collar = s3d.at(s3d.cylinder('collar', d=collar_d, h=collar_end-collar_start), y=collar_start, z=axis, rx=-90)
    lip = s3d.at(s3d.cylinder('lip', d=barrel_d+10, h=5), y=rod_end-3, z=axis, rx=-90)
    solid = s3d.join(rod, barrel, core, collar, lip)
    s3d.material(solid, 'steel', color='#72777b')
    return s3d.group('shaft', solid)


def coil_spring(d=80, wire_d=12, pitch=32.7, length=218, axis=47, phase=3):
    solid = s3d.wire('spring', path=s3d.helix(d=d, pitch=pitch, h=length, left=True), d=wire_d)
    solid = s3d.at(solid, rx=-90, y=phase, z=axis)
    s3d.material(solid, 'steel', color='#484d51')
    return s3d.group('coil_spring', solid)


def end_plate(w=143.5, t=14, axis=71.7, corner=110, corner_d=19, seat_d=92, seat_l=15, hole_d=48):
    plate = s3d.cylinder('plate', d=w, h=t)
    corners = s3d.at(s3d.cylinder('corners', d=corner_d, h=t), on=s3d.grid(nx=2, ny=2, px=corner, py=corner))
    plate = s3d.join(plate, corners)
    plate = s3d.hole(plate, d=hole_d, csk=(76,90))
    seat = s3d.at(s3d.tube('seat', d=seat_d, d_in=hole_d, h=seat_l), z=t-1)
    rim = s3d.at(s3d.tube('rim', d=104, d_in=80, h=7), z=t+seat_l-2)
    solid = s3d.join(plate, seat, rim)
    solid = s3d.at(solid, rx=-90, z=axis)
    s3d.material(solid, 'painted_metal', color='#52585b')
    return s3d.group('end_plate', solid)


def fork_bridge(w=81, d=34, h=82, t=5):
    wall = s3d.at(s3d.box('bridge', w=w, d=t, h=h), y=-d/2+t/2)
    top = s3d.at(s3d.box('upper_lip', w=w, d=d, h=t), z=h-t)
    bottom = s3d.box('lower_lip', w=w, d=d, h=t)
    solid = s3d.join(wall, top, bottom)
    s3d.material(solid, 'steel', color='#73797d')
    fork_cheek_placed = s3d.at(fork_cheek(), x=-38.5, y=98, z=-19.2)
    fork_cheek_image = s3d.transform(s3d.copy(fork_cheek_placed), mirror='x')
    return s3d.group('fork_bridge', solid, fork_cheek_placed, fork_cheek_image)


def fork_cheek(t=4, start=-111, end=104, bottom=0, top=100, tip_y=82, tip_z=60, tip_hole=20, small_hole=13):
    profile = s3d.poly([(start,21),(start,top),(-72,top),s3d.spline([(-53,75),(-25,61),(10,60),(54,73)]),(70,76),s3d.spline([(86,80),(99,73),(end,60),(96,45),(88,24)]),s3d.spline([(45,9),(0,bottom),(-35,2),(-69,10)] )])
    solid = s3d.extrude('cheek', profile, h=t)
    solid = s3d.hole(solid, d=tip_hole, on=(tip_y,tip_z))
    solid = s3d.hole(solid, d=small_hole, on=s3d.grid(nx=4, px=28).move(x=0,y=26))
    solid = s3d.hole(solid, d=7, on=(-73,40))
    solid = s3d.at(solid, rx=90, rz=90, x=-t/2)
    s3d.material(solid, 'steel', color='#7d8387')
    return s3d.group('fork_cheek', solid)


def side_mount(w=43, d=34, h=55, t=4, post_d=16, base=11.3, post_y=-4):
    lower = s3d.at(s3d.extrude('ear', s3d.rect(w=w,d=d,r=8), h=t), z=base)
    upper = s3d.at(s3d.copy(lower), z=base+h-t)
    post = s3d.at(s3d.cylinder('post', d=post_d,h=h), x=6,y=post_y,z=base)
    solid = s3d.join(lower,upper,post)
    s3d.material(solid, 'steel', color='#73797d')
    return s3d.group('side_mount',solid)
