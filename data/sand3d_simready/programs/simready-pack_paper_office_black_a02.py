import sand3d as s3d


def slab():
    """The whole slab: its base and the parts on it, in the world, in millimetres."""
    rectangular_slab_placed = rectangular_slab()
    return s3d.assembly("slab", rectangular_slab_placed)


def rectangular_slab(w=212.2, d=303, h=62.1):
    """A broad, low rectangular solid with a flat top, straight vertical sides, and square corners. Its longer dimension runs along Y, with no lips, grooves, or separate layers."""
    return s3d.group("rectangular_slab_group", s3d.box("rectangular_slab", w, d, h))
