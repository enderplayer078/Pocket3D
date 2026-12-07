import sand3d as s3d


def panel():
    """The whole panel: its base and the parts on it, in the world, in millimetres."""
    framed_panel_placed = framed_panel()
    return s3d.assembly("panel", framed_panel_placed)


def framed_panel(w=9.7, d=269.6, h=409.3):
    """A thin rectangular panel spanning Y and Z, with its flat unbroken back facing -X. The +X front has a broad flat center surrounded by a shallow narrow groove with beveled inner edges and a slim continuous outer border; all four outer corners remain square."""
    return s3d.group("framed_panel_group", s3d.box("framed_panel", w, d, h))
