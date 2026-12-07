import sand3d as s3d


def knife():
    grip = s3d.at(handle(), x=0, y=0, z=0.7)
    edge = s3d.at(blade(), x=0, y=0, z=8.3)
    return s3d.assembly("knife", grip, edge)


def handle(h=16.5, butt=-178.4, root=-7, guard_w=46.6, guard_d=8, guard_x=6.5):
    sections = [(butt, 2, 1), (-170, 26, 0), (-160, 32, 1), (-140, 24, -4), (-100, 28, -2), (-48, 22, -5), (-27, 25, -3), (root, 29, -2)]
    grip = s3d.loft("grip", *[s3d.station(z=y-butt, w=w, d=h if y != butt else h/8, x=x, n=3) for y,w,x in sections])
    grip = s3d.at(grip, rx=-90, y=butt, z=h/2)
    guard = s3d.at(s3d.box("guard", w=guard_w, d=guard_d, h=h*0.85), x=guard_x, y=root-guard_d/2, z=h*0.075)
    guard = s3d.fillet(guard, r=guard_d/3)
    grip = s3d.join(grip, guard)
    s3d.material(grip, "plastic", color="#292a28")
    return s3d.group("handle", grip)


def blade(h=1.4):
    outline = s3d.poly([(-14,-9), (25,-9), s3d.spline([(25,-9),(23,50),(18,119),(8,181),(-8,223)]), s3d.spline([(-8,223),(-14,162),(-15,90),(-14,-9)])])
    steel = s3d.extrude("blade", outline, h=h)
    s3d.material(steel, "steel", color="#a5a8ab")
    return s3d.group("blade", steel)
