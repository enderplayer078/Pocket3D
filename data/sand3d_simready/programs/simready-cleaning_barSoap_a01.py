import sand3d as s3d


def cushion():
    block = s3d.at(padded_block(), x=-0.4, y=-2.4, z=0.1)
    return s3d.assembly("cushion", block)


def padded_block(w=60, d=93.8, h=32.5):
    block = s3d.body("padding",
        plan=[(-d/2, 24), (-45, 50), (-39, w), (25, w), (40, 58), (44, 52), (d/2, 25)],
        top=[(-d/2, 25), (-45, 30), (-41, h), (25, 31.5), (40, 31), (43.4, 29), (d/2, 22)],
        bottom=[(-d/2, 8), (-45, 2), (-41, 0), (25, 1), (40, 2.5), (44, 5), (d/2, 11)], n=4.3)
    s3d.material(block, "rubber", color="#e6e6e6")
    return s3d.group("padded_block", block)
