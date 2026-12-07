import sand3d as s3d


def fork():
    handle_placed = s3d.at(handle(), y=-95.5, z=0.2)
    head_placed = s3d.at(head(), y=40, z=0.2)
    return s3d.assembly("fork", handle_placed, head_placed)


def handle(w=15, t=1.8, length=136):
    sections = [(0, 0.5, 0.9), (2, 9, 0.9), (7, w, 0.9), (15, w, 1), (55, 11.8, 2), (100, 9, 3.2), (125, 8.6, 3.8), (length, 10, 3.8)]
    solid = s3d.loft("handle", *[s3d.station(z=y, w=width, d=t, y=-height, n=6) for y, width, height in sections])
    solid = s3d.at(solid, rx=-90)
    s3d.material(solid, "steel", color="#a6a6a6")
    return s3d.group("handle_group", solid)


def head(w=34, t=1.8, length=32):
    sections = [(0, 9.5, 3.8), (5, 15, 3.5), (10, 26, 2), (18, 33, 0.9), (25, w, 0.8), (length, 33.8, 1.2)]
    solid = s3d.loft("head", *[s3d.station(z=y, w=width, d=t, y=-height, n=5) for y, width, height in sections])
    solid = s3d.at(solid, rx=-90)
    s3d.material(solid, "steel", color="#a6a6a6")
    outer_tine_placed = s3d.at(outer_tine(), x=13, y=31, z=0)
    outer_tine_image = s3d.transform(s3d.copy(outer_tine_placed), mirror="x")
    inner_tine_placed = s3d.at(inner_tine(), x=4.3, y=31, z=0)
    inner_tine_image = s3d.transform(s3d.copy(inner_tine_placed), mirror="x")
    return s3d.group("head_group", solid, outer_tine_placed, outer_tine_image, inner_tine_placed, inner_tine_image)


def outer_tine(w=7.8, t=1.7, length=42.9):
    sections = [(0, w, 1.2), (8, 6.4, 2.8), (19, 5.3, 5.6), (30, 4, 10), (38, 2.7, 14.4), (length, 0.2, 17.4)]
    solid = s3d.loft("outer_tine", *[s3d.station(z=y, w=width, d=t if y < length else t/5, y=-height, n=5) for y, width, height in sections])
    solid = s3d.at(solid, rx=-90)
    s3d.material(solid, "steel", color="#a6a6a6")
    return s3d.group("outer_tine_group", solid)


def inner_tine(w=7.2, t=1.7, length=42.9):
    sections = [(0, w, 1.2), (8, 6, 2.8), (19, 5, 5.6), (30, 3.8, 10), (38, 2.5, 14.4), (length, 0.2, 17.4)]
    solid = s3d.loft("inner_tine", *[s3d.station(z=y, w=width, d=t if y < length else t/5, y=-height, n=5) for y, width, height in sections])
    solid = s3d.at(solid, rx=-90)
    s3d.material(solid, "steel", color="#a6a6a6")
    return s3d.group("inner_tine_group", solid)
