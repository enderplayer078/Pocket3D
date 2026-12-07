import sand3d as s3d


def slab():
    """The whole slab: its base and the parts on it, in the world, in millimetres."""
    slab_body_placed = s3d.at(slab_body(), x=0.6, y=1.3)
    return s3d.assembly("slab", slab_body_placed)


def slab_body(w=437.4, d=602, h=84.4):
    """A broad rectangular slab with straight vertical sides, square corners, and a flat top. A narrow shallow groove runs along Y near the middle of the top, dividing it into two nearly equal flush sections."""
    return s3d.group("slab_body_group", s3d.box("slab_body", w, d, h))
