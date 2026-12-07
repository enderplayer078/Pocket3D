import sand3d as s3d


def bowed_rod():
    body = s3d.at(bowed_body(), x=-4, y=-0.5, z=3.94)
    straight = s3d.at(straight_collar(), x=-164, y=-3.5, z=0.415)
    hook = s3d.at(hook_collar(), x=156, y=-3.5, z=0.415)
    return s3d.assembly("bowed_rod", body, straight, hook)


def bowed_body(w=284, d=35, bow=5.5):
    path = s3d.spline([(-w/2, -bow/2, d/2), (0, bow/2, d/2), (w/2, -bow/2, d/2)], tangents=((1,0,0),(1,0,0)))
    solid = s3d.sweep("bowed_body", s3d.circle(d=d), path=path)
    s3d.material(solid, "rubber", color="#454749")
    return s3d.group("bowed_body_group", solid)


def straight_collar(w=52, d=42.05, end_d=34, groove=1, pitch=10):
    solid = collar_shape(w=w, d=d, end_d=end_d, groove=groove, pitch=pitch)
    extension = s3d.at(straight_extension(), x=-51.9, z=(d-17)/2)
    return s3d.group("straight_collar_group", solid, extension)


def collar_shape(w, d, end_d, groove, pitch):
    profile = s3d.poly([(0,-w/2),(end_d/2,-w/2),(d/2,-w/2+3),(d/2,w/2-3),(end_d/2,w/2),(0,w/2)])
    solid = s3d.revolve("collar", profile)
    solid = s3d.at(solid, ry=90, z=d/2)
    tool = s3d.tube("groove", d=d+2, d_in=d-2*groove, h=groove*2)
    tool = s3d.at(tool, ry=90, x=-groove, z=d/2)
    tools = s3d.at(tool, on=s3d.grid(nx=4, px=pitch))
    solid = s3d.cut(solid, tools)
    s3d.material(solid, "rubber", color="#383a3c")
    return solid


def straight_extension(w=54.7, d=17, tip_d=14, tip_l=9):
    solid = s3d.at(s3d.cylinder("stem", d=d, h=w-tip_l), ry=90, x=-w/2+tip_l, z=d/2)
    tip = s3d.at(s3d.cylinder("tip", d=tip_d, h=tip_l+1), ry=90, x=-w/2, z=d/2)
    solid = s3d.join(solid, tip)
    s3d.material(solid, "steel", color="#777b7e")
    return s3d.group("straight_extension_group", solid)


def hook_collar(w=52, d=42.05, end_d=34, groove=1, pitch=10):
    solid = collar_shape(w=w, d=d, end_d=end_d, groove=groove, pitch=pitch)
    extension = s3d.at(hooked_extension(), x=74.9, y=-24.5, z=(d-25)/2)
    return s3d.group("hook_collar_group", solid, extension)


def hooked_extension(w=99.9, h=25, stem_d=18, start_y=24.5, bend_x=11, end_x=36, end_y=-18, tip_l=13):
    path = s3d.spline([(-w/2,start_y,h/2),(bend_x,start_y,h/2),(end_x,start_y-25,h/2),(end_x,end_y,h/2)], tangents=((1,0,0),(0,-1,0)))
    solid = s3d.sweep("hook_stem", s3d.circle(d=stem_d), path=path)
    tip = s3d.at(s3d.cylinder("hook_tip", d=h, h=tip_l), rx=90, x=end_x, y=end_y+tip_l/2, z=h/2)
    solid = s3d.join(solid, tip)
    s3d.material(solid, "steel", color="#777b7e")
    return s3d.group("hooked_extension_group", solid)
