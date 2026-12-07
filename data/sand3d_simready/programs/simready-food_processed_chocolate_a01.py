import sand3d as s3d


def relief_panel():
    panel = s3d.at(grid_panel(), x=-1.076, y=0.001038, z=0.05)
    return s3d.assembly("relief_panel", panel)


def grid_panel(w=17.84, d=140.1, h=277.7, back=8, pad_w=33.4, pad_h=53.5, pitch_y=35.7, pitch_z=56, taper=30):
    backing = s3d.at(s3d.box("backing", w=back, d=d, h=h), x=(back-w)/2)
    pad = s3d.extrude("projection", s3d.rect(w=pad_w, d=pad_h), h=w-back+0.1, taper=taper)
    face = s3d.Frame(origin=(-w/2+back-0.1, 0, h/2), normal=(1, 0, 0), up=(0, 0, 1))
    pads = s3d.at(pad, on=s3d.grid(nx=4, ny=5, px=pitch_y, py=pitch_z, on=face))
    panel = s3d.join(backing, pads)
    limit = s3d.box("bounds", w=w, d=d, h=h)
    panel = s3d.intersect(panel, limit)
    s3d.material(panel, kind="plastic", color="#635044")
    return s3d.group("grid_panel", panel)
