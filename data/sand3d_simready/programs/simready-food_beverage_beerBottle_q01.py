import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(base_d=53, body_d=55, neck_d=24.5, h=192, shoulder_z=115, shoulder_mid_z=135, shoulder_mid_d=38, neck_z=153, t=1.5, punt_h=12, punt_d=15, cap_z=189.3):
    r = body_d / 2
    b = base_d / 2
    n = neck_d / 2
    m = shoulder_mid_d / 2
    outline = s3d.poly([(b-t, 0), (b, t), (r, shoulder_z), s3d.spline([(r, shoulder_z), (m, shoulder_mid_z), (n, neck_z)], tangents=((0,1),(0,1))), (n, h), (n-t,h), (n-t,neck_z), s3d.spline([(n-t,neck_z),(m-t,shoulder_mid_z),(r-t,shoulder_z)], tangents=((0,-1),(0,-1))), (b-t,t*2), (punt_d/2,punt_h+t), (0,punt_h+t), (0,punt_h), (punt_d/2,punt_h), (b-t*2,0)])
    skin = s3d.revolve("glass_bottle", outline)
    s3d.material(skin, "glass", color="#263b20")
    closure = s3d.at(cap(), z=cap_z)
    return s3d.group("bottle_body", skin, closure)


def cap(d=24, lip_d=27, h=10, lip_h=2, top_d=23):
    closure = s3d.revolve("closure", s3d.poly([(0,0),(d/2,0),(lip_d/2,lip_h),(d/2,lip_h*2),(top_d/2,h),(0,h)]))
    s3d.material(closure, "painted_metal", color="#baa66a")
    return s3d.group("cap", closure)
