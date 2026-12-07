import sand3d as s3d


def carton():
    """The whole carton: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = s3d.at(box_body(), y=0.3)
    return s3d.assembly("carton", box_body_placed)


def box_body(w=360.9, d=363.6, h=364.3):
    """Nearly cubic closed box with sharp corners and continuous flat sides. Shallow inset rectangular panels leave slim perimeter borders, with subtle horizontal breaks near the top and bottom; the flat top aligns with the sides."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
