import sand3d as s3d


def exit_panel():
    strip = s3d.at(edge_strip(), y=27, z=0.1)
    return s3d.assembly("exit_panel", strip)


def edge_strip(w=24.47, d=54, h=260.2, shoulder=4, bevel=2):
    outline = s3d.poly(pts=[(-w/2, -d/2), (w/2, -d/2), (w/2, d/2-shoulder), (w/2-bevel, d/2), (-w/2+bevel, d/2), (-w/2, d/2-shoulder)])
    strip = s3d.extrude("mounting_strip", outline, h=h)
    s3d.material(strip, kind="aluminium", color="#999c9e")
    plate = s3d.at(panel(), y=154.1, z=0)
    return s3d.group("edge_strip", strip, plate)


def panel(w=10.6, d=266.2, h=260, radius=15):
    plate = s3d.extrude("sign_panel", s3d.rect(w=h, d=d, r=radius), h=w, both=True)
    plate = s3d.at(plate, ry=90, z=h/2)
    s3d.material(plate, kind="plastic", color="#197445", roughness=0.45)
    return s3d.group("panel", plate)
