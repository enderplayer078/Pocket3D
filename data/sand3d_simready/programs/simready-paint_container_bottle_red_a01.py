import sand3d as s3d


def dropper_bottle():
    bottle_placed = s3d.at(bottle(), z=0)
    cap_placed = s3d.at(cap(), z=45)
    return s3d.assembly("dropper_bottle", bottle_placed, cap_placed)


def bottle(d=50, h=46, neck=34, heel=2):
    outline = s3d.poly([(0, 0), (d/2-heel, 0), s3d.tangent_arc(to=(d/2, heel)), (d/2, 33), s3d.spline([(d/2, 33), (24.4, 35.5), (22, 38), (18, 40.5), (neck/2, 42.5)], tangents=((0, 1), (0, 1))), (neck/2, h), (0, h)])
    solid = s3d.revolve("glass_bottle", outline)
    s3d.material(solid, "glass", color="#61351d", roughness=0.25)
    return s3d.group("bottle_group", solid)


def cap(d=36.5, h=18, ring_d=36.8, ring_h=2, wall=1.5, plug_d=32):
    solid = s3d.cylinder("cap", d=d, h=h-0.2)
    s3d.fillet(solid, r=1.2, edges="top")
    s3d.shell(solid, t=wall, open="bottom")
    ring = s3d.tube("lower_ring", d=ring_d, d_in=d-2*wall, h=ring_h)
    s3d.fillet(ring, r=ring_h/4)
    plug = s3d.cylinder("inner_plug", d=plug_d, h=h-wall)
    s3d.join(solid, ring, plug)
    s3d.material(solid, "plastic", color="#242424", roughness=0.36)
    bulb_placed = s3d.at(bulb(), z=h-0.4)
    return s3d.group("cap_group", solid, bulb_placed)


def bulb(d=18, h=23.93):
    outline = s3d.poly([(0, 0), (d/2, 0), s3d.spline([(d/2, 0), (d/2, 1), (8.4, 4), (8.3, 15), (7.7, 18.5), (6, 21.8), (3, h-0.3), (0, h)])])
    solid = s3d.revolve("rubber_bulb", outline)
    s3d.material(solid, "rubber", color="#252525", roughness=0.65)
    return s3d.group("bulb_group", solid)
