import sand3d as s3d


def actuator():
    base = s3d.at(housing(), x=16.9)
    return s3d.assembly("actuator", base)


def housing(w=17.6, d=8.3, h=8.3, shaft_x=-8.3, socket_x=22, connector_x=12.8, band=0.15):
    p = s3d.poly([(0, -w/2), (2.7, -w/2), (d/2, -w/2+1.5), (d/2, w/2-1), (3.5, w/2-0.3), (1.5, w/2-0.3), (1.5, w/2), (0, w/2)])
    body = s3d.revolve("housing", p)
    collar_a = s3d.at(s3d.cylinder("housing_collar", d=d+band, h=band), z=1.1)
    collar_b = s3d.at(s3d.cylinder("housing_collar", d=d+band, h=band), z=3.1)
    body = s3d.at(s3d.join(body, collar_a, collar_b), ry=90, z=h/2)
    s3d.material(body, "steel", color="#73777a")
    sh = s3d.at(shaft(), x=shaft_x-16.9, z=1.6)
    so = s3d.at(upright_socket(), x=socket_x-16.9, z=6.0)
    co = s3d.at(side_connector(), x=connector_x-16.9, y=-3, z=h/2)
    return s3d.group("housing", body, sh, so, co)


def shaft(w=33.7, d=5.1, h=5.1, tip_d=1.6, collar_d=3.8, mid_d=4.2, band=0.12):
    p = s3d.poly([(0,-w/2), (tip_d/2,-w/2), (tip_d/2,-10.5), (collar_d/2,-10.5), (collar_d/2,-3.3), (mid_d/2,-3.3), (mid_d/2,1.8), (d/2,1.8), (d/2,w/2), (0,w/2)])
    body = s3d.revolve("shaft", p)
    collar = s3d.at(s3d.extrude("end_collar", s3d.polygon(n=6, d=collar_d+0.5), h=0.8), z=-10.5)
    band_a = s3d.at(s3d.cylinder("shaft_band", d=d+band, h=band), z=1.8)
    band_b = s3d.at(s3d.cylinder("shaft_band", d=mid_d+band, h=band), z=-0.8)
    body = s3d.join(body, collar, band_a, band_b)
    body = s3d.at(body, ry=90, z=h/2)
    flat = s3d.at(s3d.box("flat", w=4, d=d*2, h=1), x=13.3, z=h-band*3)
    body = s3d.cut(body, flat)
    s3d.material(body, "brushed_steel", color="#989c9e")
    return s3d.group("shaft", body)


def upright_socket(w=4.4, d=6.2, h=8.57, wall=1):
    body = s3d.extrude("socket", s3d.rect(w=w, d=d, r=w/3), h=h)
    body = s3d.pocket(body, s3d.rect(w=w-2*wall, d=d-2*wall, r=wall/2), depth=2, on=body.face("top"))
    pins = s3d.at(s3d.box("contacts", w=0.5, d=0.5, h=1.5), on=s3d.grid(nx=1, ny=3, py=1.5), z=h-2)
    s3d.material(body, "plastic", color="#34383a")
    s3d.material(pins, "brass", color="#c3ac70")
    return s3d.group("upright_socket", body, pins)


def side_connector(length=11.4, root_d=4.0, barrel_d=3.2, hex_d=4.8, root_w=5.8):
    root = s3d.extrude("root", s3d.rect(w=root_w, d=root_d-1, r=0.6), h=3.5)
    neck = s3d.at(s3d.cylinder("neck", d=3, h=2), z=3.3)
    shoulder = s3d.at(s3d.extrude("hex", s3d.polygon(n=6, d=hex_d), h=2.0), z=5)
    barrel = s3d.at(s3d.cylinder("barrel", d=barrel_d-0.4, h=length-6.8), z=6.8)
    tip = s3d.at(s3d.cylinder("terminal", d=barrel_d, h=2.4), z=length-2.4)
    body = s3d.join(root, neck, shoulder, barrel, tip)
    body = s3d.hole(body, d=2.2, depth=2, on=body.face("top"))
    body = s3d.at(body, rx=90, rz=4)
    s3d.material(body, "steel", color="#888d90")
    return s3d.group("side_connector", body)
