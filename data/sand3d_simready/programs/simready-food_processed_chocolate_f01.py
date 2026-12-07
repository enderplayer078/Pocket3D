import sand3d as s3d


def slab():
    """The whole slab: its base and the parts on it, in the world, in millimetres."""
    panel_placed = panel()
    return s3d.assembly("slab", panel_placed)


def panel(w=8.9, d=79.3, h=133.1):
    """A plain rectangular slab with flat parallel broad faces in the YZ plane, straight edges, and square corners. Its small thickness runs along X."""
    return s3d.group("panel_group", s3d.box("panel", w, d, h))
