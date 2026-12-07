import sand3d as s3d


def relief_panel():
    placed = s3d.at(panel(), x=0.1404, y=0.0325, z=0.24)
    return s3d.assembly("relief_panel", placed)


def panel(w=7, d=70, h=160, backing=3.5, bevel_angle=30, overlap=0.1, columns=4, rows=6):
    base = s3d.at(s3d.box("backing", w=backing, d=d, h=h), x=(backing-w)/2)
    tile = s3d.extrude("raised_block", s3d.rect(w=d/columns, d=h/rows), h=w-backing+overlap, taper=bevel_angle)
    frames = s3d.grid(nx=columns, ny=rows, px=d/columns, py=h/rows, on=s3d.Frame(origin=(backing-w/2-overlap, 0, h/2), normal=(1, 0, 0), up=(0, 0, 1)))
    blocks = s3d.at(tile, on=frames)
    base = s3d.join(base, blocks)
    s3d.material(base, kind="plastic", color="#777777", roughness=0.6)
    return s3d.group("panel", base)
