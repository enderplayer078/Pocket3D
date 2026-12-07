import sand3d as s3d


def paddle():
    main = s3d.at(handle(), y=-77.3, z=0.1)
    return s3d.assembly("paddle", main)


def handle(d=168.6, diameter=9.3, h=10.3):
    shaft = s3d.cylinder("shaft", d=diameter, h=d)
    shaft = s3d.fillet(shaft, r=1, edges="top bottom")
    shaft = s3d.at(shaft, rx=-90, y=-d/2, z=h/2)
    s3d.material(shaft, "plastic", color="#dedede")
    head = s3d.at(blade(), y=122.6, z=0)
    return s3d.group("handle", shaft, head)


def blade(w=48.5, d=80.1, h=10.38):
    sections = [(-d/2, 11, 9, 5), (-26, 20, 9, 5), (-10, 34, 9, 4.5), (6, 44, 7, 4), (22, w, 5, 5), (33, w, 4, 7), (38, 46, 3, 8.5), (d/2, 40, 2, 9)]
    head = s3d.loft("blade", *[s3d.station(z=y, w=width, d=thickness, y=h/2-height, n=4.8) for y, width, thickness, height in sections])
    head = s3d.at(head, rx=-90, z=h/2)
    s3d.material(head, "plastic", color="#777777")
    return s3d.group("blade", head)
