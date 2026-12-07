import sand3d as s3d


def bottle():
    body_placed = s3d.at(body(), x=-1.4, y=1.5)
    shoulder_placed = s3d.at(shoulder(), x=-1.4, y=1.5, z=194)
    return s3d.assembly("bottle", body_placed, shoulder_placed)


def body(w=66.4, d=114.3, h=202):
    solid = s3d.loft("body", s3d.station(z=0, w=48, d=78, n=3), s3d.station(z=10, w=w, d=103, n=4), s3d.station(z=22, w=61, d=111, n=4.7), s3d.station(z=45, w=54, d=d, n=4.5), s3d.station(z=100, w=54, d=108, n=4.4), s3d.station(z=145, w=52, d=93, n=4.1), s3d.station(z=160, w=50, d=87, n=3.7), s3d.station(z=180, w=40, d=81, n=2.8), s3d.station(z=h, w=52, d=98, n=4))
    s3d.material(solid, "plastic", color="#e7ba22")
    return s3d.group("body_group", solid)


def shoulder(w=61, d=105, h=48):
    solid = s3d.loft("shoulder", s3d.station(z=0, w=42, d=88, n=2.9), s3d.station(z=9, w=55, d=100, n=4.5), s3d.station(z=17, w=w, d=d, n=4.6), s3d.station(z=22, w=w, d=101, n=4.4), s3d.station(z=30, w=54, d=78, n=3.9), s3d.station(z=39, w=43, d=56, n=3.4), s3d.station(z=h, w=31, d=33, n=2))
    s3d.material(solid, "plastic", color="#e7ba22")
    top_fitting_placed = s3d.at(top_fitting(), z=44)
    return s3d.group("shoulder_group", solid, top_fitting_placed)


def top_fitting(w=34, d=31, h=32.9):
    collar = s3d.cone("lower_collar", d=w, h=6, d2=28)
    raised = s3d.at(s3d.cylinder("raised_collar", d=d, h=12), z=7)
    taper = s3d.at(s3d.cone("collar_step", d=28, h=4, d2=d), z=4)
    crown = s3d.at(s3d.cone("crown", d=d, h=4, d2=21), z=18)
    stem = s3d.at(s3d.cylinder("stem", d=16, h=h-20), z=20)
    disk = s3d.at(s3d.cylinder("disk", d=21, h=1), z=h-1)
    solid = s3d.join(collar, raised, taper, crown, stem, disk)
    s3d.material(solid, "plastic", color="#bb2720")
    return s3d.group("top_fitting_group", solid)
