import sand3d as s3d


def oil_bottle():
    body = s3d.at(bottle_body(), x=-3, y=0, z=0)
    cap = s3d.at(screw_cap(), x=-3, y=30, z=318.3)
    return s3d.assembly('oil_bottle', body, cap)


def bottle_body(w=90, h=327, corner=18, bow=4, neck=68):
    sections = []
    for z, width, depth, y, recess in [(0,78,141,-4,0), (8,86,152,-4,0), (25,86,155,-4,0), (96,w,155,-4,0), (203,w,151,-7,0), (235,w,146,-9,0), (278,w,137,-7,9), (306,w,101,14,9), (h,neck,76,30,0)]:
        a = width/2
        b = depth/2
        c = min(corner+recess*2, a-bow)
        outline = s3d.spline([(0,-b), (a-c,-b), (a-c/2,-b+c/2), (a-bow,-b+c/2), (a,-b/2), (a-recess,0), (a,b/2), (a-bow,b-c/2), (a-c/2,b-c/2), (a-c,b), (0,b), (-a+c,b), (-a+c/2,b-c/2), (-a+bow,b-c/2), (-a,b/2), (-a+recess,0), (-a,-b/2), (-a+bow,-b+c/2), (-a+c/2,-b+c/2), (-a+c,-b)], closed=True)
        sections.append(s3d.at(outline, y=y, z=z))
    body = s3d.loft('bottle', *sections)
    rib = s3d.wire('side_rib', path=[(0,-neck,w/2-bow),(0,-neck-corner/2,w/2-corner),(0,-neck-corner/2,-w/2+corner),(0,-neck,-w/2+bow)], d=bow, fillet=bow)
    ribs = s3d.at(rib, on=s3d.grid(nx=5, px=30, on=s3d.Frame().move(z=137).turn(ry=90)))
    s3d.join(body, ribs)
    s3d.material(body, 'plastic', color='#44484b')
    return s3d.group('bottle_body', body)


def screw_cap(d=65, h=41, rim=7, rib=2, count=40):
    base = s3d.cylinder('cap_rim', d=d+3, h=rim)
    core = s3d.at(s3d.cone('cap', d=d, d2=d-rib*2, h=h-rim), z=rim-1)
    s3d.join(base, core)
    grips = s3d.at(s3d.cylinder('grip', d=rib, h=h-rim*2), on=s3d.ring(n=count, r=d/2-rib/2), z=rim)
    s3d.join(base, grips)
    s3d.pocket(base, s3d.circle(d=d-rim*2), depth=1, on=base.face('top'))
    s3d.material(base, 'plastic', color='#25282a')
    return s3d.group('screw_cap', base)
