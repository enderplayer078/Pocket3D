import sand3d as s3d


def sprayer():
    tank_placed = s3d.at(tank(), x=-11, z=40)
    foot_placed = s3d.at(foot(), x=-11)
    lid_placed = s3d.at(lid(), x=-11, z=551)
    return s3d.assembly('sprayer', tank_placed, foot_placed, lid_placed)


def tank(d=250, h=518, hoop_d=259, hoop_h=6, pitch=127, bottom_d=277):
    solid = s3d.cylinder('tank', d=d, h=h)
    hoops = s3d.at(s3d.cylinder('hoop', d=hoop_d, h=hoop_h), z=10)
    for z in range(1, 5):
        hoop = s3d.at(s3d.cylinder('raised_band', d=hoop_d, h=hoop_h), z=10+z*pitch)
        solid = s3d.join(solid, hoop)
    ribs = s3d.at(s3d.cylinder('seam', d=8, h=h), on=s3d.ring(n=4, r=d/2, start=-5))
    bottom = s3d.cylinder('bottom_ring', d=bottom_d, h=17)
    solid = s3d.join(solid, hoops, ribs, bottom)
    s3d.material(solid, 'painted_metal', color='#67775b')
    return s3d.group('tank_group', solid)


def foot(w=340, h=43, seat_d=278, t=6, hub_d=100):
    solid = s3d.loft('foot', s3d.station(z=0,w=w,d=w,n=4), s3d.station(z=18,w=w-8,d=w-8,n=4), s3d.station(z=h,w=seat_d,d=seat_d,n=2))
    solid = s3d.shell(solid, t=t, open='start')
    profile = s3d.poly(pts=[(hub_d/2-t,-t),(w/2-t,-t),(w/2-t,t),(hub_d/2-t,t)])
    spoke = s3d.extrude('underside_rib', profile, h=h-t)
    spokes = s3d.at(spoke, on=s3d.ring(n=8, r=0))
    hub = s3d.tube('hub', d=hub_d, d_in=76, h=h-t)
    solid = s3d.join(solid, spokes, hub)
    solid = s3d.hole(solid, d=76)
    solid = s3d.at(solid, rz=-5)
    s3d.material(solid, 'painted_metal', color='#53644d')
    return s3d.group('foot_group', solid)


def lid(d=279, h=76, collar_h=47, cap_d=240):
    solid = s3d.cylinder('collar_core', d=d-13, h=collar_h)
    lower = s3d.cylinder('lower_ring', d=d, h=6)
    upper = s3d.at(s3d.cylinder('upper_ring', d=d, h=6), z=collar_h-6)
    ribs = s3d.at(s3d.box('collar_rib', w=9, d=12, h=collar_h), on=s3d.ring(n=20, r=d/2-6))
    cap = s3d.at(s3d.cone('lid_slope', d=d-5, d2=cap_d, h=h-collar_h), z=collar_h-1)
    solid = s3d.join(solid, lower, upper, ribs, cap)
    s3d.material(solid, 'painted_metal', color='#617156')
    bridge_handle_placed = s3d.at(bridge_handle(), y=8, z=69)
    hose_fitting_placed = s3d.at(hose_fitting(), x=-7, y=-119, z=73)
    upright_nozzle_placed = s3d.at(upright_nozzle(), x=11, y=154, z=65)
    return s3d.group('lid_group', solid, bridge_handle_placed, hose_fitting_placed, upright_nozzle_placed)


def bridge_handle(w=77, d=205, h=113, t=23, stem_d=31, bar_d=18):
    profile = s3d.poly(pts=[(-d/2,0),(-d/2,h*0.27),(-d/2+t*2,h), (d/2-t,h),(d/2,h*0.8),(d/2,0),(d/2-t,0),(d/2-t,h-t),(-d/2+t*2.4,h-t),(-d/2+t,h*0.27),(-d/2+t,0)], fillet=10)
    solid = s3d.extrude('handle', profile, h=w, both=True)
    solid = s3d.at(solid, rx=90, rz=90)
    s3d.material(solid, 'painted_metal', color='#5a6951')
    stem = s3d.at(s3d.cylinder('pump_stem', d=stem_d, h=h-t), y=-8)
    foot_ring = s3d.at(s3d.cylinder('pump_mount', d=stem_d*1.8, h=t/3), y=-8)
    bar = s3d.at(s3d.cylinder('operating_bar', d=bar_d, h=d), x=-80, y=-d/2, z=30, rx=-90)
    supports = s3d.at(s3d.box('bar_mount', w=bar_d, d=bar_d, h=30), on=s3d.grid(nx=1, ny=2, py=120), x=-80)
    bar = s3d.join(bar, supports)
    s3d.material(bar, 'brass', color='#8a7951')
    s3d.material(stem, 'brass', color='#8a7951')
    s3d.material(foot_ring, 'painted_metal', color='#5a6951')
    return s3d.group('bridge_handle_group', solid, stem, foot_ring, bar)


def hose_fitting(d=82, length=102, angle=65, rib=7):
    solid = s3d.at(s3d.cylinder('elbow', d=d*0.75, h=length*0.62), y=24, rx=35)
    coupling = s3d.cylinder('coupling', d=d, h=length*0.62)
    rim = s3d.cylinder('coupling_ring', d=d+6, h=10)
    end = s3d.at(s3d.cylinder('end_ring', d=d+4, h=10), z=length*0.62-10)
    ribs = s3d.at(s3d.box('coupling_rib', w=rib, d=rib, h=length*0.62), on=s3d.ring(n=12, r=d/2))
    coupling = s3d.join(coupling, rim, end, ribs)
    coupling = s3d.at(coupling, y=4, z=43, rx=angle)
    solid = s3d.join(solid, coupling)
    s3d.material(solid, 'brass', color='#877447')
    hose_placed = s3d.at(hose(), x=18, y=119, z=-624)
    return s3d.group('hose_fitting_group', solid, hose_placed)


def hose(d=25, low=53):
    descending = s3d.spline(pts=[(-25,-175,699),(-27,-270,690),(-15,-319,573),(22,-288,433),(83,-175,263),(128,50,93),(8,145,low)])
    wrap = s3d.spline(pts=[(8,145,low),(-140,0,low),(39,-153,93),(146,-63,178),(81,117,348),(20,169,518),(0,154,690)])
    first = s3d.wire('descending_hose', path=descending, d=d)
    second = s3d.wire('return_hose', path=wrap, d=d)
    solid = s3d.join(first, second)
    s3d.material(solid, 'rubber', color='#292d27')
    return s3d.group('hose_group', solid)


def upright_nozzle(d=34, h=208):
    solid = s3d.cylinder('socket', d=d, h=36)
    body = s3d.at(s3d.cone('wand_body', d=d+8, d2=d*0.65, h=90), z=32)
    neck = s3d.at(s3d.cylinder('neck', d=d*0.6, h=49), z=119)
    tip = s3d.at(s3d.cylinder('tip', d=11, h=h-164), z=164)
    solid = s3d.join(solid, body, neck, tip)
    s3d.material(solid, 'brass', color='#8a7951')
    return s3d.group('upright_nozzle_group', solid)
