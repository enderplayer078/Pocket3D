import sand3d as s3d


def enclosure():
    """The whole enclosure: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = box_body()
    return s3d.assembly("enclosure", box_body_placed)


def box_body(w=560.2, d=577.2, h=205.3):
    """A broad rectangular enclosure with straight vertical walls and nearly square corners. Its flat top has a narrow shallow groove running along Y near the middle of X, and its side walls have a subtle horizontal step near the bottom without an overhanging lid."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
