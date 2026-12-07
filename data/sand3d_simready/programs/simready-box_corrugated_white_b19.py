import sand3d as s3d


def carton():
    """The whole carton: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = s3d.at(box_body(), x=0.2)
    return s3d.assembly("carton", box_body_placed)


def box_body(w=299.4, d=467.4, h=302.1):
    """A closed rectangular cardboard box elongated along Y, with height nearly equal to its width. Its flat top and flush vertical faces meet at straight, crisp edges without a projecting lid or surface details."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
