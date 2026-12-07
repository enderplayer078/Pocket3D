import sand3d as s3d


def sign():
    """The whole sign: its base and the parts on it, in the world, in millimetres."""
    sign_panel_placed = s3d.at(sign_panel(), x=6, z=0.1)
    return s3d.assembly("sign", sign_panel_placed)


def sign_panel(w=12, d=1001, h=417.6):
    """A single thin rectangular sign panel in the YZ plane, with straight edges and square corners. The three flush bands form one continuous slab; lettering, arrows, and hairline seams are omitted."""
    return s3d.group("sign_panel_group", s3d.box("sign_panel", w, d, h))
