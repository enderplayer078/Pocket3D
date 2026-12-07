import sand3d as s3d


def carton():
    body = s3d.at(carton_body(), x=2.6, y=0.7, rz=3)
    cap = s3d.at(screw_cap(), x=3, y=-15, z=133.8)
    return s3d.assembly("carton", body, cap)


def carton_body(w=66, d=68, h=134.5, foot_w=53, foot_d=54, shoulder_w=59, shoulder_d=62, seam_d=1.5):
    body = s3d.loft("carton", s3d.station(z=0, w=foot_w, d=foot_d, n=20), s3d.station(z=15, w=57, d=59, n=5), s3d.station(z=41, w=65, d=67, n=2.4), s3d.station(z=67, w=w, d=d, n=2.2), s3d.station(z=93, w=w, d=d, n=2.3), s3d.station(z=119, w=62, d=63, n=3.6), s3d.station(z=h, w=shoulder_w, d=shoulder_d, n=20))
    seam = s3d.at(s3d.box("top_fold", w=shoulder_w, d=seam_d, h=seam_d), y=7, z=h-seam_d/2)
    s3d.join(body, seam)
    s3d.material(body, kind="plastic", color="#eee6d2")
    return s3d.group("carton_body", body)


def screw_cap(d=30, collar_d=33, h=16.2, collar_h=2):
    collar = s3d.cylinder("collar", d=collar_d, h=collar_h)
    cap = s3d.at(s3d.cylinder("cap", d=d, h=h-collar_h), z=collar_h-0.2)
    s3d.join(collar, cap)
    s3d.material(collar, kind="plastic", color="#f5f4ed")
    return s3d.group("screw_cap", collar)
