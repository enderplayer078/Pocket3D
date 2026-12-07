import sand3d as s3d


def curved_blade():
    strip = s3d.at(tapered_strip(), x=-5, y=3.274, z=-0.048)
    return s3d.assembly("curved_blade", strip)


def tapered_strip(h=2.27, width=1.8):
    sections = []
    for x, y, thickness in [(-43.8,15.2,0.02),(-36,5,0.65),(-24,-4,1.3),(-8,-7.8,1.95),(8,-6.5,2.05),(23,0.8,2.15),(30,7,2.27),(33.7,11.6,1.5)]:
        sections.append(s3d.station(z=x+5, w=thickness, d=width if thickness>0.02 else thickness, y=y-3.274))
    body = s3d.loft("strip", *sections)
    body = s3d.at(body, ry=90, z=h/2)
    s3d.material(body, "steel", color="#888888")
    return s3d.group("tapered_strip", body)
