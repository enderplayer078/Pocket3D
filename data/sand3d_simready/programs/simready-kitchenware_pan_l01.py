import sand3d as s3d


def frying_pan():
    pan = s3d.at(pan_body(), y=23, z=0.3)
    return s3d.assembly('frying_pan', pan)


def pan_body(radius=113, h=35.4, floor=6, base=80, rim=1.5, lip_reach=116.65, lip_depth=16):
    profile = s3d.poly([(0, 0), (base, 0), s3d.spline([(base, 0), (92, 3), (103, 13), (110, 25), (radius, h)]), (radius-rim, h), s3d.spline([(radius-rim, h), (103, 23), (94, 13), (base, floor)]), (0, floor)])
    bowl = s3d.revolve('bowl', profile)
    lip = s3d.loft('pouring_lip', s3d.station(z=25, w=rim*2, d=lip_depth, x=110), s3d.station(z=h, w=lip_reach-radius+rim, d=lip_depth/2, x=(lip_reach+radius-rim)/2))
    twin = s3d.transform(s3d.copy(lip), mirror='x')
    bowl = s3d.join(bowl, lip, twin)
    s3d.material(bowl, 'aluminium', color='#b8b8b8', roughness=0.55)
    grip = s3d.at(handle(), y=-191, z=15.2)
    return s3d.group('pan_body', bowl, grip)


def handle(w=26, d=147, h=19, neck_w=15, neck_l=19, hole_d=10, tip_offset=10):
    grip = s3d.box('grip', w=w, d=d, h=h)
    grip = s3d.fillet(grip, r=h/2-1)
    grip = s3d.at(grip, y=-(161.6-d)/2)
    grip = s3d.hole(grip, d=hole_d, on=(0, -161.6/2+tip_offset))
    neck = s3d.at(s3d.box('neck', w=neck_w, d=neck_l, h=h*0.8), y=161.6/2-neck_l/2, z=h*0.1)
    neck = s3d.fillet(neck, r=3)
    grip = s3d.join(grip, neck)
    s3d.material(grip, 'aluminium', color='#777777', roughness=0.55)
    return s3d.group('handle', grip)
