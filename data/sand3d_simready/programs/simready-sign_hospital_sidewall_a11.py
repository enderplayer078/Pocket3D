import sand3d as s3d


def plaque():
    panel_placed = s3d.at(panel(), x=18.89, y=157.8, z=14.4)
    return s3d.assembly("plaque", panel_placed)


def panel(w=11, d=314.2, h=260.2, corner=15):
    plate = s3d.extrude("panel", s3d.rect(w=d, d=h, r=corner), h=w)
    plate = s3d.at(plate, x=-w / 2, z=h / 2, rx=90, rz=90)
    s3d.material(plate, "painted_metal", color="#888888")
    strip = s3d.at(edge_strip(), y=27.7 - 157.8, z=0)
    return s3d.group("panel_group", plate, strip)


def edge_strip(w=24.5, d=54, h=260.2, shoulder=4, edge=1):
    outline = s3d.poly([(-w / 2, -d / 2 + edge), (-w / 2 + edge, -d / 2), (w / 2 - edge, -d / 2), (w / 2, -d / 2 + edge), (w / 2, d / 2 - shoulder), s3d.tangent_arc(to=(w / 2 - shoulder, d / 2)), (-w / 2 + shoulder, d / 2), s3d.tangent_arc(to=(-w / 2, d / 2 - shoulder))])
    strip = s3d.extrude("edge_strip", outline, h=h)
    s3d.material(strip, "painted_metal", color="#888888")
    return s3d.group("edge_strip_group", strip)
