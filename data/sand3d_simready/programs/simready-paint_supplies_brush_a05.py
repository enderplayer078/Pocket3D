import sand3d as s3d


def probe():
    """The whole probe: its base and the parts on it, in the world, in millimetres."""
    shaft_placed = s3d.at(shaft(), x=10.1, y=17, z=0.1)
    flattened_head_placed = s3d.at(flattened_head(), x=10.4, y=-123.3, z=0.6)
    return s3d.assembly("probe", shaft_placed, flattened_head_placed)


def shaft(w=5.2, d=268.6, h=5.5):
    """A very long, straight round metal shaft running along Y, with nearly constant diameter and a softly rounded free end at positive Y."""
    return s3d.group("shaft_group", s3d.box("shaft", w, d, h))


def flattened_head(w=8.8, d=17.2, h=4.4):
    """A short flattened metal head aligned along Y at the negative end of the shaft. Its narrow neck broadens toward the tip, where small sideways projections create a crosswise outline."""
    return s3d.group("flattened_head_group", s3d.box("flattened_head", w, d, h))
