import sand3d as s3d


def box():
    """The whole box: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = box_body()
    return s3d.assembly("box", box_body_placed)


def box_body(w=514.3, d=508, h=522.3):
    """A nearly cubical solid with broad flat faces, straight vertical sides, and sharp square corners. Its flat top meets the sides flush, with no overhang."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
