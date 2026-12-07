import sand3d as s3d


def panelled_door():
    slab = s3d.at(door_slab(), x=-5.3875, y=0.04033, z=0)
    return s3d.assembly("panelled_door", slab)


def door_slab(w=73.38, h=172, back=3, slope=1, rise=2.357, panel_w=20.8, panel_h=39.5, pitch_y=23.2, pitch_z=42, recess=1, rim=1.2):
    frame = s3d.Frame(origin=(0, 0, h / 2), normal=(1, 0, 0), up=(0, 0, 1))
    backing = s3d.loft("backing", s3d.station(z=0, w=w, d=h, n=100), s3d.station(z=back, w=w, d=h, n=100), s3d.station(z=back+slope, w=w-2*slope, d=h-2*slope, n=100))
    backing = s3d.at(backing, on=frame)
    panel = raised_panel(w=panel_w, h=panel_h, rise=rise, recess=recess, rim=rim, slope=slope)
    panels = s3d.at(panel, on=s3d.grid(nx=3, ny=4, px=pitch_y, py=pitch_z, on=frame), z=back+slope-rim/10)
    backing = s3d.join(backing, panels)
    s3d.material(backing, kind="painted_metal", color="#777570")
    return s3d.group("door_slab", backing)


def raised_panel(w, h, rise, recess, rim, slope):
    panel = s3d.loft("panel", s3d.station(z=0, w=w+2*slope, d=h+2*slope, n=100), s3d.station(z=rise, w=w, d=h, n=100))
    tool = s3d.loft("recess", s3d.station(z=rise-recess, w=w-2*rim, d=h-2*rim, n=100), s3d.station(z=rise+rim/10, w=w-rim, d=h-rim, n=100))
    return s3d.cut(panel, tool)
