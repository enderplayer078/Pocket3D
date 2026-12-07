import sand3d as s3d


def fish():
    root = s3d.at(body(), x=3, y=0, z=0.5)
    return s3d.assembly('fish', root)


def body(mid=42.2, n=1.8):
    sections = [(-276,2,5),(-255,29,38),(-160,110,74),(-100,136,84),(-35,150,77),(100,128,59),(180,85,43),(294,43,16)]
    skin = s3d.loft('body', *[s3d.station(z=y, w=w, d=h, n=n) for y,w,h in sections])
    skin = s3d.at(skin, rx=-90, z=mid)
    s3d.material(skin, 'steel', color='#667b81')
    tail = s3d.at(forked_tail(), x=1, y=332, z=36.2)
    crest = s3d.at(spiny_crest(), x=90, y=7, z=38.2)
    rear = s3d.at(rear_fin(), x=76, y=153, z=38.7)
    under = s3d.at(underside_fin(), x=-64, y=174, z=38.7)
    upper = s3d.at(swept_fin(), x=-68, y=-43, z=50.5)
    lower = s3d.at(lower_swept_fin(), x=-68, y=-43, z=2.5)
    return s3d.group('body', skin, tail, crest, rear, under, upper, lower)


def forked_tail(w=170, d=116, h=3):
    outline = s3d.poly([(-20,-d/2),(-35,-25),(-w/2,d/2),(0,d/2-13),(w/2,d/2),(40,-25),(23,-d/2)])
    ob = s3d.at(s3d.extrude('tail', outline, h=h), z=6-h/2)
    s3d.material(ob, 'steel', color='#566b70', roughness=0.6)
    return s3d.group('forked_tail', ob)


def spiny_crest(w=44, d=166, h=3):
    pts=[(-20,-d/2),(-12,-55)]
    for y in [-50,-33,-16,1,18,35,52]:
        pts.extend([(w/2,y-5),(0,y),(-2,y+7)])
    pts.extend([(-10,d/2),(-24,d/2)])
    ob=s3d.at(s3d.extrude('crest',s3d.poly(pts),h=h),z=(8-h)/2)
    s3d.material(ob,'steel',color='#536a70',roughness=0.6)
    return s3d.group('spiny_crest',ob)


def rear_fin(w=72,d=86,h=3):
    p=s3d.poly([(-w/2,-d/2),(w/2-7,4),(w/2,6),(16,20),(-w/2,d/2),(-w/2+5,10)])
    ob=s3d.at(s3d.extrude('rear',p,h=h),z=(7-h)/2)
    s3d.material(ob,'steel',color='#596e74',roughness=0.6)
    return s3d.group('rear_fin',ob)


def underside_fin(w=64,d=77,h=3):
    p=s3d.poly([(w/2,-d/2),(-w/2,4),(-5,d/2),(w/2,15)])
    ob=s3d.at(s3d.extrude('under',p,h=h),z=(7-h)/2)
    s3d.material(ob,'steel',color='#596e74',roughness=0.6)
    return s3d.group('underside_fin',ob)


def swept_fin(w=96,d=91,h=32):
    p=s3d.poly([(w/2,-d/2),(-w/2,15),(-w/2+6,26),(5,15),(w/2,d/2)])
    ob=s3d.extrude('swept',p,h=2)
    ob=s3d.at(ob,ry=-18,z=h/2)
    s3d.material(ob,'steel',color='#5d747a',roughness=0.6)
    return s3d.group('swept_fin',ob)


def lower_swept_fin(w=96,d=91,h=32):
    p=s3d.poly([(w/2,-d/2),(-w/2,15),(-w/2+6,26),(5,15),(w/2,d/2)])
    ob=s3d.extrude('lower_swept',p,h=2)
    ob=s3d.at(ob,ry=18,z=h/2)
    s3d.material(ob,'steel',color='#5d747a',roughness=0.6)
    return s3d.group('lower_swept_fin',ob)
