import sand3d as s3d


def frying_pan():
    pan_placed = s3d.at(pan(), z=1)
    return s3d.assembly("frying_pan", pan_placed)


def pan(r=130, h=66.3, floor=15, flat=96, wall=4):
    profile = s3d.poly([(0, 0), (flat, 0), s3d.spline([(flat, 0), (110, 3), (120, 17), (128, 37), (r, 57), (r-1, h)]), (r-wall, h), s3d.spline([(r-wall, h), (113, 26), (109, 20), (103, 16), (flat, floor)]), (0, floor)])
    bowl = s3d.revolve("bowl", profile)
    s3d.material(bowl, "steel", color="#65666a", roughness=0.4)
    handle_placed = s3d.at(handle(), y=-226.1, z=28)
    return s3d.group("pan_group", bowl, handle_placed)


def handle(length=220.1, grip=34, neck=25, depth=31, axis_height=18, shoulder=198, tip=22):
    body = s3d.loft("grip", s3d.station(z=0, w=neck, d=23), s3d.station(z=55, w=neck+2, d=25), s3d.station(z=85, w=neck+1, d=24), s3d.station(z=shoulder-12, w=grip, d=depth), s3d.station(z=shoulder-5, w=grip, d=depth), s3d.station(z=shoulder, w=tip, d=depth-8))
    body = s3d.at(body, rx=90, y=length/2, z=axis_height)
    end = s3d.box("end_projection", w=tip-6, d=length-shoulder+2, h=3)
    end = s3d.at(end, y=-length/2+(length-shoulder)/2, z=axis_height+10)
    s3d.join(body, end)
    s3d.material(body, "brushed_steel", color="#77797b", roughness=0.35)
    return s3d.group("handle_group", body)
