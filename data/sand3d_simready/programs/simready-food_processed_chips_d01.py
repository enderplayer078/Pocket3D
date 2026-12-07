import sand3d as s3d


def cushion():
    part = s3d.at(cushion_body(), z=0.34)
    return s3d.assembly("cushion", part)


def cushion_body(lean=-1.5, shift=-2, fullness=2.8, tip_fullness=2.4):
    sections = [(-72.426, 119, 22, 21, shift, 1.2), (-52, 114, 36, 11, -3, fullness), (-35, 105, 43.5, 2.5, shift, fullness), (-16, 99, 44.92, 0, -4, fullness), (5, 97, 43, 2, shift, tip_fullness), (34, 105, 35, 10, 0, 3), (63, 115, 27.5, 20, 0, tip_fullness), (79.974, 126.8, 23.5, 22.5, -0.8, 1.2)]
    core = s3d.loft("stuffed_fabric", *[s3d.station(z=-y, w=width, d=top-bottom, x=center, y=(top+bottom)/2, n=n) for y, width, top, bottom, center, n in reversed(sections)])
    core = s3d.at(core, rx=90, ry=lean)
    s3d.material(core, kind="fabric", color="#dedbd4")
    return s3d.group("cushion_body", core)
