import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    cap = s3d.at(crown_cap(), z=220)
    return s3d.assembly("bottle", body, cap)


def bottle_body(h=222, neck_r=13, body_r=29.5):
    outline = s3d.poly([(0, 3), (14, 2), (25, 0), s3d.spline([(25, 0), (29, 4), (30, 15), (body_r, 43), (body_r, 121), (29, 130), (26, 138), (21, 146), (19, 155)]), (neck_r, 218), (neck_r, h), (0, h)])
    skin = s3d.revolve("glass_bottle", outline)
    s3d.material(skin, "glass", color="#29451f", roughness=0.22)
    return s3d.group("bottle_body", skin)


def crown_cap(d=29, h=12.5, skirt_h=7, crimp_d=2, count=21):
    cap = s3d.revolve("cap", s3d.poly([(0, 0), (d/2-2, 0), (d/2-1, 2), (d/2-2, 4), (d/2, skirt_h), (d/2-1, h-1), (d/2-3, h), (0, h)]))
    bumps = s3d.at(s3d.sphere("crimp", d=crimp_d), on=s3d.ring(n=count, r=d/2-crimp_d/2), z=skirt_h-crimp_d/2)
    cap = s3d.join(cap, bumps)
    s3d.material(cap, "painted_metal", color="#b9a15a", roughness=0.35)
    return s3d.group("crown_cap", cap)
