import sand3d as s3d


def enclosure():
    """The whole enclosure: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = s3d.at(box_body(), x=-1.7, y=3.6)
    return s3d.assembly("enclosure", box_body_placed)


def box_body(w=560.2, d=577.2, h=205.3):
    """A broad rectangular box with straight vertical sides, crisp corners, and a flush flat top. A narrow recessed channel runs along Y near the middle of the top; a shallow stepped band follows the bottom perimeter without appreciably widening the outline."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
