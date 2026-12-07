import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), x=-0.5, z=0)
    return s3d.assembly("bottle", body)


def bottle_body(radius=24.7, h=216):
    outline = s3d.poly([(0, 0), (19, 0), s3d.spline([(19, 0), (22, 2), (23.7, 7), (24, 25), (radius, 50), (radius, 124), (24, 133), (21, 140), (16, 150), (14.3, 157), (13.2, 180), (11.6, 205), (11.6, h)]), (0, h)])
    glass = s3d.revolve("glass_bottle", outline)
    s3d.material(glass, "glass", color="#253c20", roughness=0.22)
    closure = s3d.at(cap(), z=211)
    label = s3d.at(body_label(), z=21)
    return s3d.group("bottle_body", glass, closure, label)


def cap(d=25, h=18.3, lip=1.1):
    band = s3d.cylinder("cap_band", d=d, h=h)
    band = s3d.fillet(band, r=lip, edges="top bottom")
    rim = s3d.at(s3d.cylinder("cap_lip", d=d+lip, h=lip*2), z=h-lip*2)
    rim = s3d.fillet(rim, r=lip/2)
    band = s3d.join(band, rim)
    s3d.material(band, "painted_metal", color="#292721", roughness=0.35)
    return s3d.group("cap", band)


def body_label(r=25.05, t=1, h=88, gap=12):
    outline = s3d.poly([(r, 0), s3d.arc(center=(0, 0), r=r, start=0, end=360-gap), ((r-t), 0)])
    outer = s3d.cylinder("label", d=r*2, h=h)
    inner = s3d.cylinder("inside", d=(r-t)*2, h=h*2)
    outer = s3d.cut(outer, inner)
    s3d.material(outer, "fabric", color="#d5c89d", roughness=0.85)
    return s3d.group("body_label", outer)
