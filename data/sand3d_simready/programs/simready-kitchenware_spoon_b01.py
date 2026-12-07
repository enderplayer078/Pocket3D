import sand3d as s3d


def spoon():
    base = s3d.at(bowl(), y=29.3, z=0.2)
    return s3d.assembly("spoon", base)


def bowl(w=35, d=60.5, h=10.6, t=1, tilt=5.5):
    cup = s3d.loft("cup", s3d.station(z=0, w=1, d=1, y=-8), s3d.station(z=1, w=14, d=20, y=-7), s3d.station(z=3, w=25, d=37, y=-5), s3d.station(z=6, w=32, d=51, y=-2), s3d.station(z=h, w=w, d=d))
    cup = s3d.shell(cup, t=t, open="end")
    cup = s3d.at(cup, rx=tilt)
    s3d.material(cup, "steel", color="#b0b0b0")
    stem = s3d.at(handle(), y=-94.5, z=0)
    return s3d.group("bowl", cup, stem)


def handle(w=8.5, d=132.4, h=9.7, t=1):
    stem = s3d.body("handle", plan=[(-d/2, 0.2), (-d/2+3, w), (-45, w), (35, 3.5), (59, 4), (d/2, 10)], top=[(-d/2, t), (d/2, h)], bottom=[(-d/2, 0), (d/2, h-t)], n=2)
    s3d.material(stem, "steel", color="#b0b0b0")
    return s3d.group("handle", stem)