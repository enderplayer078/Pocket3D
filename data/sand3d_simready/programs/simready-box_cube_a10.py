import sand3d as s3d


def box():
    """The whole box: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = box_body()
    return s3d.assembly("box", box_body_placed)


def box_body(w=903.1, d=918.8, h=921.6):
    """A closed rectangular box with flat faces, straight edges, and sharp corners. Its flush top and sides align with the world axes."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
