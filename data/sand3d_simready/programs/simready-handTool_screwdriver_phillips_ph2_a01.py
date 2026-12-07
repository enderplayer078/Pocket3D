import sand3d as s3d


def screwdriver():
    grip = s3d.at(handle(), x=4.686, y=8.4, z=0.175)
    blade = s3d.at(shaft(), x=4.686, y=-132.6, z=16.37)
    return s3d.assembly("screwdriver", grip, blade)


def handle(w=33.94, d=94, h=32.39, opening_w=5, opening_l=11, opening_y=31):
    sections = [(-47, 17), (-44, 20), (-34, 16), (-24, 20), (-8, 30), (4, 33.6), (14, w), (24, 32), (38, 25), (45, 16), (47, 1)]
    grip = s3d.loft("grip", *[s3d.station(z=y+d/2, w=diam, d=diam*h/w) for y, diam in sections])
    grip = s3d.at(grip, rx=-90, y=-d/2, z=h/2)
    opening = s3d.at(s3d.extrude("opening", s3d.slot(l=opening_l, d=opening_w), h=h), y=opening_y, rz=90)
    grip = s3d.cut(grip, opening)
    s3d.material(grip, "plastic", color="#343b41")
    return s3d.group("handle", grip)


def shaft(diameter=5, length=96, tip_length=8, point_d=0.8, groove_d=2.6):
    rod = s3d.at(s3d.cylinder("shaft", d=diameter, h=length-tip_length), z=tip_length)
    tip = s3d.cone("cross_head", d=point_d, h=tip_length, d2=diameter)
    tool = s3d.cone("groove", d=groove_d, h=tip_length, d2=point_d)
    tools = s3d.at(tool, on=s3d.ring(n=4, r=diameter/3, start=45))
    tip = s3d.cut(tip, tools)
    rod = s3d.join(tip, rod)
    rod = s3d.at(rod, rx=-90)
    s3d.material(rod, "chrome", color="#adb2b8")
    return s3d.group("shaft", rod)
