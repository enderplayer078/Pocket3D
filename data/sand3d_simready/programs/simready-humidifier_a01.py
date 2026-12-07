import sand3d as s3d


def bollard():
    base = s3d.at(foot(), z=0)
    stem = s3d.at(shaft(), z=18)
    return s3d.assembly("bollard", base, stem)


def foot(d=314, h=20, bevel=3, neck_d=192, neck_h=28):
    base = s3d.revolve("foot", profile=[(0,0),(d/2,0),(d/2,h-bevel),(d/2-bevel,h),(neck_d/2+11,h),(neck_d/2+3,h+4),(neck_d/2,h+14),(neck_d/2,h+neck_h),(0,h+neck_h)])
    s3d.material(base, kind="painted_metal", color="#66696b")
    return s3d.group("foot", base)


def shaft(d=240, h=942, bottom=29, inner_d=200, inner_upper=150, rim_d=188, recess_d=134, recess_depth=17, cap=4):
    body = s3d.revolve("shaft", profile=[(d/2,bottom),(d/2,h-2),(d/2-2,h),(rim_d/2,h),(recess_d/2,h-recess_depth),(0,h-recess_depth),(0,h-recess_depth-cap),(recess_d/2,h-recess_depth-cap),(inner_upper/2,h-29),(inner_upper/2,577),(inner_d/2,683),(inner_d/2,bottom)])
    s3d.material(body, kind="painted_metal", color="#66696b")
    return s3d.group("shaft", body)
