import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0.2)
    return s3d.assembly("bottle", body)


def bottle_body(r=29.95, h=221.5, t=1.2, base_r=26, base_h=4, shoulder_z=130, neck_r=11, neck_z=200):
    shoulder = [(r, shoulder_z), (28.5,137), (19,154), (17,160), (14,178), (neck_r,neck_z)]
    mouth = [(neck_r,neck_z), (11,203), (12,206), (10,214), (11,218), (9,h)]
    inner_shoulder = [(x-t,z) for x,z in reversed(shoulder)]
    inner_mouth = [(x-t,z) for x,z in reversed(mouth)]
    profile = s3d.poly([(0,0), (base_r,0), s3d.spline([(base_r,0),(r,base_h)], tangents=((1,0),(0,1))), (r,shoulder_z), s3d.spline(shoulder), s3d.spline(mouth), (mouth[-1][0]-t,h), s3d.spline(inner_mouth), s3d.spline(inner_shoulder), (r-t,base_h), (base_r,t), (0,t)])
    body = s3d.revolve("bottle_glass", profile)
    s3d.material(body, "glass", color="#304526", roughness=0.23)
    return s3d.group("bottle_body", body)
