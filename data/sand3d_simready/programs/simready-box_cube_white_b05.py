import sand3d as s3d


def carton():
    """The whole carton: its base and the parts on it, in the world, in millimetres."""
    box_body_placed = box_body()
    return s3d.assembly("carton", box_body_placed)


def box_body(w=314, d=309, h=314):
    """A closed cardboard box with flat, nearly square faces and crisp upright edges. Its flush top has a narrow recessed join running along Y through the middle, separating the two broad top flaps."""
    return s3d.group("box_body_group", s3d.box("box_body", w, d, h))
