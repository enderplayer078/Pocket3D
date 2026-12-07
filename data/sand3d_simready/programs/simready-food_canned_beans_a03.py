import sand3d as s3d


def tin():
    body = s3d.at(can_body(), y=1, z=2)
    top = s3d.at(top_lid(), y=1, z=98)
    bottom = s3d.at(bottom_lid(), y=1, z=0)
    return s3d.assembly("tin", body, top, bottom)


def can_body(w=75, d=73, h=98):
    body = s3d.extrude("body", s3d.ellipse(w=w, d=d), h=h)
    s3d.material(body, "steel", color="#898b8c", roughness=0.5)
    return s3d.group("can_body", body)


def top_lid(d=75, h=4.1, t=1, disc_r=20, ring_r=23, outer_ring_r=32, inner_ring_r=29, rim_r=36):
    lid = s3d.revolve("pressed_lid", s3d.poly([(0,0), (d/2,0), (d/2,h), (rim_r,h), (rim_r,t), (outer_ring_r,2*t), (inner_ring_r,t), (ring_r,2*t), (disc_r,t), (0,t)]))
    s3d.material(lid, "steel", color="#989a9b", roughness=0.45)
    return s3d.group("top_lid", lid)


def bottom_lid(d=75, h=4, t=1, disc_r=20, ring_r=23, outer_ring_r=32, inner_ring_r=29, rim_r=36):
    lid = s3d.revolve("pressed_base", s3d.poly([(0,h), (d/2,h), (d/2,0), (rim_r,0), (rim_r,3*t), (outer_ring_r,2*t), (inner_ring_r,3*t), (ring_r,2*t), (disc_r,3*t), (0,3*t)]))
    s3d.material(lid, "steel", color="#989a9b", roughness=0.45)
    return s3d.group("bottom_lid", lid)
