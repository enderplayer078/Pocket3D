import sand3d as s3d


def bar():
    # Measured world placements: section centre X, axial centre Y, and bottom Z.
    body_placed = s3d.at(body(), x=-1.92, y=-1.03, z=0.02)
    collared_cap_placed = s3d.at(collared_cap(), x=-1.92, y=-57.88, z=0.4)
    plain_cap_placed = s3d.at(plain_cap(), x=-1.92, y=56.32, z=0.8)
    return s3d.assembly('bar', body_placed, collared_cap_placed, plain_cap_placed)


def body(w=13.12, d=110.7, h=12.76, n=3.2):
    solid = s3d.extrude('body', s3d.superellipse(w=w, d=h, n=n), h=d)
    solid = s3d.at(solid, rx=90, y=d/2, z=h/2)
    s3d.material(solid, 'aluminium', color='#858585')
    return s3d.group('body_group', solid)


def collared_cap(w=11.3, d=6, h=11.2, collar_w=12.3, collar_h=12, collar_d=1.2, rounding=0.35):
    cap = s3d.extrude('cap', s3d.superellipse(w=w, d=h, n=3.6), h=d)
    cap = s3d.fillet(cap, r=rounding, edges='top')
    cap = s3d.at(cap, rx=90, y=d/2, z=h/2+(collar_h-h)/2)
    collar = s3d.extrude('collar', s3d.superellipse(w=collar_w, d=collar_h, n=3.2), h=collar_d)
    collar = s3d.at(collar, rx=90, y=d/2, z=collar_h/2)
    solid = s3d.join(cap, collar)
    s3d.material(solid, 'plastic', color='#777777')
    return s3d.group('collared_cap_group', solid)


def plain_cap(w=11.4, d=5, h=11.2, rounding=0.4):
    solid = s3d.extrude('cap', s3d.superellipse(w=w, d=h, n=3.6), h=d)
    solid = s3d.fillet(solid, r=rounding, edges='bottom')
    solid = s3d.at(solid, rx=90, y=d/2, z=h/2)
    s3d.material(solid, 'plastic', color='#777777')
    return s3d.group('plain_cap_group', solid)
