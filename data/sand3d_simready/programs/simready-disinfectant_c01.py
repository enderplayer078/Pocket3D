import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=4.8, y=-2.7)
    neck = s3d.at(bottle_neck(), x=5, y=3, z=137)
    return s3d.assembly("bottle", body, neck)


def bottle_body(w=66, d=70, h=144, shoulder=106, slope_end=2, r=5):
    outline = s3d.poly([(-d/2, 0), (d/2, 0), (d/2, h), (slope_end, h), (-d/2, shoulder)])
    solid = s3d.extrude("body", outline, h=w, both=True)
    solid = s3d.fillet(solid, r=r)
    solid = s3d.at(solid, rx=90, rz=90)
    s3d.material(solid, "plastic", color="#e4e1d8", roughness=0.45)
    return s3d.group("bottle_body", solid)


def bottle_neck(d=29, h=33.2, collar_d=32, collar_h=2, collar_z=8, r=1):
    neck = s3d.cylinder("neck", d=d, h=h)
    neck = s3d.fillet(neck, r=r, edges="top")
    collar = s3d.at(s3d.cylinder("collar", d=collar_d, h=collar_h), z=collar_z)
    collar = s3d.fillet(collar, r=r/2)
    neck = s3d.join(neck, collar)
    s3d.material(neck, "plastic", color="#e4e1d8", roughness=0.45)
    return s3d.group("bottle_neck", neck)
