import sand3d as s3d


def pebble():
    body = s3d.at(rounded_body(), x=0, y=0, z=0)
    return s3d.assembly("pebble", body)


def rounded_body(w=120.2, h=113.3, cy=56.7):
    sections = [(-80.33, 0.5, 7), (-76, 34, 6), (-67, 61, 4), (-46, 92, 0), (-21, 112, -1), (5, w, 0), (41, 104, 3), (51, 88, 4), (59, 72, 3), (66, 39, 6), (69.37, 0.5, 6)]
    rock = s3d.loft("stone", *[s3d.station(z=-y, w=width, d=width*h/w, x=x, n=2.04) for y, width, x in reversed(sections)])
    rock = s3d.at(rock, rx=90, z=cy)
    s3d.material(rock, "concrete", color="#a6a39c")
    return s3d.group("rounded_body", rock)
