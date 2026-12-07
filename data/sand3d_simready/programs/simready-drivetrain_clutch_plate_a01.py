import sand3d as s3d


def clutch_disc():
    outer = s3d.at(friction_ring(), z=4)
    carrier = s3d.at(central_carrier(), z=4)
    return s3d.assembly('clutch_disc', outer, carrier)


def friction_ring(d=280, inner=200, layer=4, gap=3):
    lower = s3d.tube('lower_facing', d=d, d_in=inner, h=layer)
    upper = s3d.at(s3d.tube('upper_facing', d=d, d_in=inner, h=layer+1), z=layer+gap)
    core = s3d.at(s3d.tube('sandwich', d=d-2, d_in=inner-2, h=1), z=layer+gap/2-0.5)
    s3d.material(lower, 'rubber', color='#494842')
    s3d.material(upper, 'rubber', color='#494842')
    s3d.material(core, 'steel', color='#777777')
    return s3d.group('friction_ring', lower, upper, core)


def central_carrier(d=198, t=3, top_d=176, window_w=63, window_d=30, radius=55):
    base = s3d.cylinder('carrier', d=d, h=t)
    base = s3d.at(base, z=2)
    s3d.hole(base, d=38)
    for a in range(4):
        tool = s3d.at(s3d.extrude('window', s3d.rect(w=window_w, d=window_d, r=4), h=t+2), y=radius, z=1)
        tool = s3d.transform(tool, rz=a*90)
        base = s3d.cut(base, tool)
    top = s3d.at(s3d.cylinder('retainer', d=top_d, h=t), z=15)
    s3d.hole(top, d=38)
    for a in range(4):
        tool = s3d.at(s3d.extrude('top_window', s3d.rect(w=window_w, d=window_d, r=4), h=t+2), y=radius, z=14)
        top = s3d.cut(top, s3d.transform(tool, rz=a*90))
    web = s3d.at(s3d.tube('rim_web', d=d-2, d_in=top_d-12, h=5), z=4)
    s3d.material(base, 'steel', color='#828488')
    s3d.material(top, 'steel', color='#96989a')
    s3d.material(web, 'steel', color='#77797b')
    hub_plate_placed = s3d.at(hub_plate(), z=-0.5)
    transverse_spring_placed = s3d.at(transverse_spring(), y=55, z=-4)
    opposite_spring_placed = s3d.at(opposite_spring(), y=-55, z=-4)
    longitudinal_spring_placed = s3d.at(longitudinal_spring(), x=55, z=-4)
    longitudinal_spring_image = s3d.transform(s3d.copy(longitudinal_spring_placed), mirror='x')
    return s3d.group('central_carrier', base, top, web, hub_plate_placed, transverse_spring_placed, opposite_spring_placed, longitudinal_spring_placed, longitudinal_spring_image)


def hub_plate(w=81, t=3, hub_d=66, bore=24, h=21):
    plate = s3d.at(s3d.extrude('square_plate', s3d.rect(w=w, d=w, r=14), h=t), z=h-t-1)
    lower = s3d.extrude('lower_plate', s3d.rect(w=w, d=w, r=14), h=t)
    hub = s3d.cylinder('hub', d=hub_d, h=h)
    hub = s3d.join(hub, plate, lower)
    s3d.hole(hub, d=bore)
    s3d.material(hub, 'steel', color='#909294')
    return s3d.group('hub_plate', hub)


def transverse_spring(length=60, diameter=23.5, wire=4, pitch=8.5):
    coil = spring_coil(length=length, diameter=diameter, wire=wire, pitch=pitch)
    return s3d.group('transverse_spring', coil)


def spring_coil(length=60, diameter=23.5, wire=4, pitch=8.5):
    coil = s3d.wire('coil', s3d.helix(d=diameter, pitch=pitch, h=length-wire), d=wire)
    coil = s3d.at(coil, ry=90, x=-(length-wire)/2, z=(diameter+wire)/2)
    s3d.material(coil, 'steel', color='#62666a')
    return coil


def opposite_spring(length=60, diameter=23.5, wire=4, pitch=8.5):
    coil = spring_coil(length=length, diameter=diameter, wire=wire, pitch=pitch)
    return s3d.group('opposite_spring', coil)


def longitudinal_spring(length=60, diameter=23.5, wire=4, pitch=8.5):
    coil = s3d.transform(spring_coil(length=length, diameter=diameter, wire=wire, pitch=pitch), rz=90)
    return s3d.group('longitudinal_spring', coil)
