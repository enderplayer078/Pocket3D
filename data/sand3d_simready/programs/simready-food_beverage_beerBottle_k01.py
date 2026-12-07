import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=1.5)
    return s3d.assembly("bottle", body)


def bottle_body(w=66, h=215):
    outline = s3d.poly([(0, 0), (27, 0), (30, 1.5), (32, 3), (w / 2, 7), (w / 2, 112), s3d.spline([(w / 2, 112), (32, 120), (29, 128), (25, 136), (20.5, 145), (20, 163), (18, 181), (12, h)]), (0, h)])
    body = s3d.revolve("glass", outline)
    s3d.material(body, "glass", color="#294627")
    cap = s3d.at(crown_cap(), z=211.7)
    return s3d.group("bottle_body", body, cap)


def crown_cap(w=31, h=17.6, top_d=26, neck_d=24, count=21, crimp=2):
    cap = s3d.revolve("cap", s3d.poly([(0, 0), (w / 2 - crimp / 2, 0), (top_d / 2, h - crimp), (top_d / 2, h), (0, h)]))
    ribs = s3d.at(s3d.cone("crimp", d=crimp, h=h / 2, d2=crimp / 2), on=s3d.ring(n=count, r=w / 2 - crimp / 2))
    cap = s3d.join(cap, ribs)
    rim = s3d.at(s3d.torus("raised_rim", d=top_d - crimp / 2, d_wire=crimp / 2), z=h - crimp / 2)
    cap = s3d.join(cap, rim)
    s3d.material(cap, "aluminium", color="#b8b5a5")
    return s3d.group("crown_cap", cap)
