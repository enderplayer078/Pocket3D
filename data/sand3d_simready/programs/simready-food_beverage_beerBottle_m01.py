import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0.65)
    cap = s3d.at(crown_cap(), z=218)
    return s3d.assembly("bottle", body, cap)


def bottle_body(h=221, base_r=28, foot_r=31.5, body_r=30.5, neck_r=17.5):
    outline = [(0,0), (base_r,0), (30,3.35), (foot_r,11.35), (30.5,25.35), (29,38.35), (body_r,133.35), (30,140), (28.5,145.35), (21,157.35), (neck_r,163), (neck_r,181.35), (16.5,193.35), (13.5,216.35), (14.5,h), (0,h)]
    solid = s3d.revolve("glass_bottle", s3d.poly(outline))
    s3d.material(solid, "glass", color="#263b16", roughness=0.22)
    return s3d.group("bottle_body", solid)


def crown_cap(h=13.1, skirt_r=15, rim_r=16.5, top_r=13.5):
    outline = [(0,0), (skirt_r,0), (skirt_r,4), (rim_r,7), (15.5,10), (top_r,h), (0,h)]
    solid = s3d.revolve("crown", s3d.poly(outline))
    s3d.material(solid, "painted_metal", color="#b6a26b", roughness=0.35)
    return s3d.group("crown_cap", solid)
