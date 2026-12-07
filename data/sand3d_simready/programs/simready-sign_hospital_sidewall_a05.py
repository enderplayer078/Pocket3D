import sand3d as s3d


def sign():
    panel = s3d.at(plate(), y=157.1)
    return s3d.assembly("sign", panel)


def plate(w=10.8, d=314.2, h=260.2, corner_r=15, strip_y=27):
    panel = s3d.extrude("panel", s3d.rect(w=d, d=h, r=corner_r), h=w)
    panel = s3d.at(panel, rx=90, rz=90, x=-w / 2, z=h / 2)
    s3d.material(panel, "plastic", color="#888888", roughness=0.6)
    strip = s3d.at(mounting_strip(), y=strip_y - d / 2)
    return s3d.group("plate_group", panel, strip)


def mounting_strip(w=24.47, d=54, h=260.2):
    strip = s3d.box("strip", w=w, d=d, h=h)
    s3d.material(strip, "plastic", color="#888888", roughness=0.6)
    return s3d.group("mounting_strip_group", strip)
