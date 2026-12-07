import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=0.3, y=-0.7)
    return s3d.assembly("bottle", body)


def bottle_body(r=24.4, h=168, neck=9.2, groove=3, pitch=8):
    outline = s3d.poly([(0, 0), (17.5, 0), s3d.spline([(20, 2), (22.7, 7), (23.6, 14), (23.8, 27), (r, 44), (r, 62), (23.6, 75), (r, 90), (r, 116), (23.6, 128), (r, 135), (22, 146), (18, 154), (neck, h)]), (0, h)])
    body = s3d.revolve("bottle_skin", outline)
    for z in range(84, 125, pitch):
        tool = s3d.at(s3d.torus("upper_groove", d=(r+groove/4)*2, d_wire=groove), z=z-groove/2)
        body = s3d.cut(body, tool)
    for z in (17, 132):
        tool = s3d.at(s3d.torus("band", d=(r+groove/4)*2, d_wire=groove), z=z-groove/2)
        body = s3d.cut(body, tool)
    s3d.material(body, "plastic", color="#dcecf0", roughness=0.28)
    closure = s3d.at(cap(), x=0, y=0.7, z=166.1)
    return s3d.group("bottle_body", body, closure)


def cap(d=18.6, h=12, lip_d=19.8, lip_h=1.4, edge=0.5, neck_h=5):
    lid = s3d.at(s3d.cylinder("closure", d=d, h=h-neck_h), z=neck_h)
    s3d.fillet(lid, r=edge)
    stem = s3d.cylinder("neck", d=d-edge*2, h=neck_h+edge)
    lip = s3d.at(s3d.cylinder("neck_lip", d=lip_d, h=lip_h+edge), z=neck_h-lip_h)
    s3d.join(lid, lip, stem)
    s3d.material(lid, "plastic", color="#e4eef2", roughness=0.35)
    return s3d.group("cap", lid)
