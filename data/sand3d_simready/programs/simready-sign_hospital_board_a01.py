import sand3d as s3d


def panel():
    """The whole panel: its base and the parts on it, in the world, in millimetres."""
    sheet_placed = s3d.at(sheet(), z=3)
    suspension_stem_placed = s3d.at(suspension_stem(), y=-643, z=557)
    suspension_stem_twin_placed = s3d.at(suspension_stem_twin(), y=643, z=557)
    return s3d.assembly("panel", sheet_placed, suspension_stem_placed, suspension_stem_twin_placed)


def sheet(w=12, d=2012, h=556):
    """A flat rectangular sheet in the YZ plane, with square corners and straight edges. Its thickness runs along X."""
    return s3d.group("sheet_group", s3d.box("sheet", w, d, h))


def suspension_stem(w=4, d=17, h=247.7):
    """A fine vertical stem above the panel, with a small mounting foot and a small cap at its upper end."""
    return s3d.group("suspension_stem_group", s3d.box("suspension_stem", w, d, h))


def suspension_stem_twin(w=4, d=17, h=247.7):
    """A matching fine vertical stem at the other inset position, with a small mounting foot and upper cap."""
    return s3d.group("suspension_stem_twin_group", s3d.box("suspension_stem_twin", w, d, h))
