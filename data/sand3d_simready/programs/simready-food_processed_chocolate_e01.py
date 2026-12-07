import sand3d as s3d


def panel():
    part = s3d.at(padded_panel(), x=0.5, y=-0.1)
    return s3d.assembly("panel", part)


def padded_panel(w=60.2, d=15.05, h=165.1, body_w=54, exponent=2.4, lip_y=1):
    levels = [(0, w, 0.6, 1.2), (5, 59, 2, 1.2), (13, 57, 5, 2.1), (18, 56, 10, exponent), (24, 55, 12, exponent), (55, body_w, d, exponent)]
    sections = []
    for z, width, depth, n in levels:
        sections.append(s3d.station(z=z, w=width, d=depth, y=lip_y * (1 - depth / d), n=n))
    for z, width, depth, n in reversed(levels):
        sections.append(s3d.station(z=h-z, w=width, d=depth, y=lip_y * (1 - depth / d), n=n))
    solid = s3d.loft("panel_skin", *sections)
    s3d.material(solid, kind="plastic", color="#555451", roughness=0.65)
    return s3d.group("padded_panel", solid)