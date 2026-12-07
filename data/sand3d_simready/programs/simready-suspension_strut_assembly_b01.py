import sand3d as s3d


def coilover():
    shaft = s3d.at(central_shaft(), x=-75, y=-27, z=50.8)
    base = s3d.at(flange(), x=-75.8, y=-165, z=0)
    spring = s3d.at(coil_spring(), x=-75, y=-35, z=25.8)
    housing = s3d.at(cylinder_housing(), x=-73.5, y=176.5, z=20.8)
    return s3d.assembly('coilover', shaft, base, spring, housing)


def central_shaft(d=39, length=252, thread_d=51, pitch=7.3, thread_h=139, wire=3):
    core = s3d.at(s3d.cylinder('piston_rod', d=d, h=length), y=-length/2, z=d/2+1.5, rx=-90)
    rib = s3d.wire('thread', s3d.helix(d=thread_d, pitch=pitch, h=thread_h), d=wire)
    rib = s3d.at(rib, y=-83, z=d/2+1.5, rx=-90)
    s3d.material(core, 'steel', color='#777b7e')
    s3d.material(rib, 'steel', color='#686b6e')
    return s3d.group('central_shaft', core, rib)


def flange(d=143.7, thick=14, seat_d=92, recess_d=78, hub_d=38, h=71.8):
    profile = [(hub_d/2,-1),(hub_d/2,-15),(recess_d/2,-15),(recess_d/2+4,-13),(d/2,-15),(d/2,-1),(seat_d/2,-1),(seat_d/2,3),(seat_d/2+4,7),(seat_d/2+4,13),(seat_d/2,15),(hub_d/2,15),(hub_d/2,3)]
    body = s3d.at(s3d.revolve('dished_flange', profile), z=h, rx=-90)
    bolt = s3d.cylinder('stud', d=7, h=14)
    head = s3d.at(s3d.extrude('bolt_head', s3d.polygon(n=6, d=14), h=5), z=9)
    bolt = s3d.join(bolt, head)
    bolts = s3d.at(bolt, on=s3d.ring(n=4, r=63, start=45, on=s3d.Frame(origin=(0,-14,h), normal=(0,-1,0))))
    s3d.material(body, 'painted_metal', color='#55585b')
    s3d.material(bolts, 'steel', color='#8b8e90')
    return s3d.group('flange', body, bolts)


def coil_spring(d=80, wire=12, pitch=32, length=218, radius=46, phase=2):
    coil = s3d.wire('spring', s3d.helix(d=d, pitch=pitch, h=length), d=wire)
    coil = s3d.at(coil, y=-length/2+phase, z=radius, rx=-90)
    coil = s3d.transform(coil, mirror='x')
    s3d.material(coil, 'steel', color='#505457', roughness=0.32)
    return s3d.group('coil_spring', coil)


def cylinder_housing(d=55, length=147, seat_d=102, seat_h=23, center_h=51, start=-90.5):
    barrel = s3d.at(s3d.cylinder('damper_barrel', d=d, h=length), y=106.5-length, z=center_h, rx=-90)
    seat = s3d.revolve('spring_seat', [(20,start),(seat_d/2,start),(seat_d/2,start+seat_h),(33,start+seat_h),(33,start+seat_h+8),(d/2,start+seat_h+14),(d/2,106.5),(0,106.5),(0,start+seat_h),(20,start+seat_h)])
    seat = s3d.at(seat, z=center_h, rx=-90)
    rim = s3d.at(s3d.tube('seat_rim', d=96, d_in=80, h=6), y=start-6, z=center_h, rx=-90)
    solid = s3d.join(seat, barrel, rim)
    s3d.material(solid, 'painted_metal', color='#6a6d70')
    mounting_eye_placed = s3d.at(mounting_eye(), x=1.5, y=133, z=35.2)
    return s3d.group('cylinder_housing', solid, mounting_eye_placed)


def mounting_eye(d=55, h=26, bore=23, rim_d=39, rim_h=2):
    eye = s3d.cylinder('eye', d=d, h=h)
    s3d.hole(eye, d=bore)
    upper = s3d.at(s3d.tube('eye_rim', d=rim_d, d_in=bore, h=rim_h+1), z=h-1)
    lower = s3d.at(s3d.tube('eye_rim_bottom', d=rim_d, d_in=bore, h=rim_h+1), z=-rim_h)
    eye = s3d.join(eye, upper, lower)
    s3d.material(eye, 'steel', color='#777b7e')
    return s3d.group('mounting_eye', eye)
