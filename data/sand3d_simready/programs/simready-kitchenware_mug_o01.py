import sand3d as s3d


def mug():
    body = s3d.at(cup_body(), z=0.1)
    return s3d.assembly("mug", body)


def cup_body(d=83.83, h=101.2, wall=2.1, base=2.5, rounding=5):
    r = d / 2
    profile = s3d.poly([(0, 0), (r-rounding, 0), s3d.tangent_arc(to=(r, rounding)), (r, h-wall/2), s3d.arc(center=(r-wall/2, h-wall/2), r=wall/2, start=0, end=180), (r-wall, base+rounding), s3d.tangent_arc(to=(r-wall-rounding, base)), (0, base)])
    cup = s3d.revolve("vessel", profile)
    s3d.material(cup, "ceramic", color="#eeeeea")
    handle = s3d.at(loop_handle(), y=-39, z=24.9)
    return s3d.group("cup_body", cup, handle)


def loop_handle(w=18, t=10, reach=44, h=54, shoulder=22, bend=37, rise=10):
    path = s3d.spline([(0,0,h), (0,-shoulder,h), (0,-bend,h-rise), (0,-reach,h/2), (0,-bend,rise), (0,-shoulder,0), (0,0,0)], tangents=((0,-1,0),(0,1,0)))
    handle = s3d.sweep("handle", s3d.ellipse(w=w, d=t), path=path)
    s3d.material(handle, "ceramic", color="#eeeeea")
    return s3d.group("loop_handle", handle)
