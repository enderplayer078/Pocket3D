import sand3d as s3d


def sleeve():
    ring = s3d.at(cylindrical_ring(), x=1.016, y=-1.059, z=0)
    return s3d.assembly("sleeve", ring)


def cylindrical_ring(d=99.82, bore=74.6, h=50.3, edge=0.4):
    ring = s3d.cylinder("sleeve_body", d=d, h=h)
    ring = s3d.hole(ring, d=bore)
    ring = s3d.fillet(ring, r=edge)
    s3d.material(ring, kind="rubber", color="#555555")
    return s3d.group("cylindrical_ring", ring)
