import sand3d as s3d


def sign_panel():
    """The whole sign_panel: its base and the parts on it, in the world, in millimetres."""
    panel_placed = s3d.at(panel(), x=6.1, z=0.1)
    return s3d.assembly("sign_panel", panel_placed)


def panel(w=12, d=1001, h=556.2):
    """A single broad rectangular grey panel with square corners and straight continuous edges. Its broad faces lie in the YZ plane, with uniform thin thickness along X; lettering, arrows, and score lines are omitted."""
    return s3d.group("panel_group", s3d.box("panel", w, d, h))
