import sand3d as s3d


def decorative_panel():
    board = s3d.at(panel_board(), x=-5.2675)
    return s3d.assembly("decorative_panel", board)


def panel_board(d=72.41, h=169.9, back=4.15, relief=2.131, pitch_y=22.9, pitch_z=41.7, panel_w=22.8, panel_h=41.6, bevel=2.7, rim=1.2, recess=0.9):
    backing = s3d.box("backing", w=back, d=d, h=h)
    backing = s3d.at(backing, x=back/2)
    panel = raised_panel(w=panel_w, h=panel_h, rise=relief, bevel=bevel, rim=rim, recess=recess)
    frame = s3d.Frame(origin=(back-0.1, 0, h/2), normal=(1, 0, 0), up=(0, 0, 1))
    panels = s3d.at(panel, on=s3d.grid(nx=3, ny=4, px=pitch_y, py=pitch_z, on=frame))
    board = s3d.join(backing, panels)
    s3d.material(board, kind="painted_metal", color="#777875")
    return s3d.group("panel_board", board)


def raised_panel(w, h, rise, bevel, rim, recess):
    panel = s3d.loft("raised_panel", s3d.station(z=0, w=w, d=h, n=8), s3d.station(z=rise, w=w-bevel, d=h-bevel, n=8))
    cutter = s3d.loft("recess", s3d.station(z=rise-recess, w=w-bevel-2*rim-2*recess, d=h-bevel-2*rim-2*recess, n=8), s3d.station(z=rise+0.1, w=w-bevel-2*rim, d=h-bevel-2*rim, n=8))
    return s3d.cut(panel, cutter)
