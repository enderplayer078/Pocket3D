import sand3d as s3d


def strip():
    """The whole strip: its base and the parts on it, in the world, in millimetres."""
    flat_strip_placed = s3d.at(flat_strip(), x=982.1, y=-43)
    return s3d.assembly("strip", flat_strip_placed)


def flat_strip(w=50, d=2000, h=1):
    """A single thin rectangular strip running along Y, with uniform width along X, straight parallel edges, and square-cut ends."""
    return s3d.group("flat_strip_group", s3d.box("flat_strip", w, d, h))
