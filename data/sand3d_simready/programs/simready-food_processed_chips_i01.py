import sand3d as s3d


def cushion():
    body = s3d.at(cushion_body(), x=0.353, y=2.7, z=0.08)
    return s3d.assembly("cushion", body)


def cushion_body(w=172, d=124.5, h=44.12, section_n=2.8):
    samples = [(0, 103, h), (26, 104, 42), (46, 107, 38), (59, 109, 33), (69, 113, 24), (77, 119, 11), (83, 120, 2), (w / 2, d, 0.5)]
    sections = []
    for x, depth, height in list(reversed(samples[1:])) + samples:
        pass
    for x, depth, height in reversed(samples[1:]):
        sections.append(s3d.station(z=w / 2 - x, w=height, d=depth, n=section_n))
    for x, depth, height in samples:
        sections.append(s3d.station(z=w / 2 + x, w=height, d=depth, n=section_n))
    skin = s3d.loft("inflated_fabric", *sections)
    skin = s3d.at(skin, x=-w / 2, z=h / 2, ry=90)
    s3d.material(skin, "fabric", color="#aaa69b")
    return s3d.group("cushion_body", skin)
