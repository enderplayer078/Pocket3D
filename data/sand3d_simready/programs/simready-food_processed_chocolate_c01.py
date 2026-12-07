import sand3d as s3d


def relief_panel():
    panel = s3d.at(patterned_panel(), x=-0.8273, y=-2.4648)
    return s3d.assembly("relief_panel", panel)


def patterned_panel(w=70.01, h=120, backing=3, relief=2.792, pad_w=16, pad_h=22.4, pitch_x=18, pitch_z=24.4):
    base = s3d.at(s3d.box("backing", w=w, d=backing, h=h), y=backing/2)
    pad = s3d.extrude("raised_rectangle", s3d.rect(w=pad_w, d=pad_h), h=relief, taper=45)
    pads = s3d.at(pad, on=s3d.grid(nx=4, ny=5, px=pitch_x, py=pitch_z, on=s3d.Frame(origin=(0, backing, h/2), normal=(0, 1, 0), up=(0, 0, 1))))
    base = s3d.join(base, pads)
    s3d.material(base, kind="plastic", color="#555555")
    return s3d.group("patterned_panel", base)
