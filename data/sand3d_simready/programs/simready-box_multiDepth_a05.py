import sand3d as s3d


def banded_box():
    """The whole banded_box: its base and the parts on it, in the world, in millimetres."""
    case_placed = s3d.at(case(), y=-1)
    top_panel_placed = s3d.at(top_panel(), x=76.5, y=-1, z=305)
    top_panel_image = s3d.transform(s3d.copy(top_panel_placed), mirror="x")
    return s3d.assembly("banded_box", case_placed, top_panel_placed, top_panel_image)


def case(w=306, d=309, h=307):
    """Nearly cubical body with straight sides and softly rounded vertical corners. Four shallow horizontal grooves encircle the upper sides at heights of approximately 135, 178, 221, and 263 mm, leaving a tall plain lower section."""
    return s3d.group("case_group", s3d.box("case", w, d, h))


def top_panel(w=152, d=307, h=5):
    """Flat half-width lid panel with slightly softened outer edges, flush with its reflected partner. The two panels share the square outer outline and meet at a narrow straight seam running along Y."""
    return s3d.group("top_panel_group", s3d.box("top_panel", w, d, h))
