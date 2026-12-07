import sand3d as s3d


def enclosure():
    base = s3d.at(body_01(), x=5, y=8, z=0)
    lid = s3d.at(lid_01(), x=5, y=25.5, z=320)
    s3d.joint('joint_lid_01_joint_00', lid, on=s3d.local(base, 0, -157, 323), kind='revolute', axis='-X', range=(-110, 0))
    return s3d.assembly('enclosure', base, lid)


def body_01(w=159, d=293, bottom=98, shoulder=217, h=326, t=2, plate_x=80.5, front=-192, rear=113, foot=55, notch=44, plate_top=213, wall=3.5, pitch=54, return_d=21):
    lower = s3d.at(s3d.extrude('lower_box', s3d.rect(w=w, d=d, r=16), h=shoulder-bottom+t), y=-12, z=bottom)
    upper = s3d.loft('upper_box', s3d.station(z=shoulder, w=w, d=d, y=-12, n=12), s3d.station(z=287, w=w, d=352, y=16, n=12), s3d.station(z=h, w=w, d=352, y=16, n=12))
    s3d.join(lower, upper)
    s3d.shell(lower, t=wall, open='+Z')
    ledge = s3d.at(s3d.box('front_return', w=w-wall, d=return_d, h=h-bottom-wall), y=-12-d/2+return_d/2, z=bottom+wall/2)
    s3d.join(lower, ledge)
    outline = s3d.poly([(front,0),(-rear,0),(-rear+notch,notch+t*6),(-rear+notch+t*2,notch),(foot-t*4,notch),(foot,notch/2),(foot,0),(rear,0),(rear,plate_top),(notch/6,plate_top),(notch/6,plate_top-notch),(-rear-notch/2,plate_top-notch),(-rear-notch/2-t*2,plate_top-notch*2)], fillet=t*2)
    plate = s3d.extrude('support_plate', outline, h=t)
    channel = s3d.poly([(-t,notch+t),(t,notch+t),(t,plate_top-wall),(-t,plate_top-wall),(-t,plate_top-notch),(-wall,plate_top-notch),(-wall,notch+t)])
    s3d.pocket(plate, channel, depth=t/2, on=s3d.grid(nx=2, px=pitch, on=plate.face('top')).move(x=-pitch/2, y=-notch))
    s3d.pocket(plate, channel, depth=t/2, on=plate.face('top').move(x=pitch))
    plate = s3d.at(plate, x=plate_x-t/2, rx=90, rz=90)
    twin = s3d.transform(s3d.copy(plate), mirror='x')
    s3d.material(lower, 'plastic', color='#44484b')
    s3d.material(plate, 'painted_metal', color='#484c50')
    s3d.material(twin, 'painted_metal', color='#484c50')
    return s3d.group('body_01', lower, plate, twin)


def lid_01(w=165, d=355, h=60):
    cap = s3d.loft('cap', s3d.station(z=6, w=159, d=d-4, n=12), s3d.station(z=10, w=w, d=d, n=12), s3d.station(z=28, w=w, d=341, y=2, n=10), s3d.station(z=44, w=162, d=303, y=4, n=8), s3d.station(z=54, w=152, d=248, y=7, n=5), s3d.station(z=h-2, w=137, d=209, y=7, n=3), s3d.station(z=h, w=110, d=150, y=7, n=3))
    s3d.material(cap, 'plastic', color='#41464a')
    return s3d.group('lid_01', cap)
