import sand3d as s3d


def apple():
    fruit_placed = s3d.at(fruit(), x=0.1, y=1, z=0.1)
    return s3d.assembly("apple", fruit_placed)


def fruit(w=69.6, d=64.2, h=60, bottom=4, rim=59.5, hollow=49.5, tilt=3, hollow_stretch=1.7, shoulder=57.5):
    curve = s3d.spline([(6,bottom), (14,0.5), (23,bottom), (30.5,13), (w/2,32), (33,43), (28,52), (21,shoulder), (14,rim), (9,rim-2), (5,54), (2,hollow)], tangents=((1,0),(-1,0)))
    outline = s3d.poly([(0,bottom), curve, (0,hollow)])
    skin = s3d.revolve("skin", outline)
    bowl = s3d.spline([(2,hollow), (5,54), (9,rim-2), (14,rim), (23,h+5)], tangents=((1,0),(1,1)))
    tool = s3d.revolve("hollow_tool", s3d.poly([(0,hollow), bowl, (23,h*2), (0,h*2)]))
    tool = s3d.scale(tool, s=(1.02,hollow_stretch,1))
    tool = s3d.at(tool, z=-0.1)
    skin = s3d.cut(skin, tool)
    skin = s3d.scale(skin, s=(1,d/w,1))
    skin = s3d.at(skin, z=-h/2)
    skin = s3d.transform(skin, rx=-tilt, ry=tilt)
    skin = s3d.transform(skin, z=h/2)
    s3d.material(skin, "glossy_plastic", color="#b52c20", roughness=0.32)
    stalk = s3d.at(stem(), x=-0.1, y=-1, z=48)
    return s3d.group("fruit_group", skin, stalk)


def stem(h=19, diameter=2.2, bend=3):
    path = s3d.spline([(0,0,0), (0,-0.4,h/3), (-bend/2,-bend,h*2/3), (-bend,-bend*1.5,h)], tangents=((0,0,1),(0,0,1)))
    stalk = s3d.wire("stalk", path, d=diameter)
    s3d.material(stalk, "walnut", color="#654025")
    return s3d.group("stem_group", stalk)
