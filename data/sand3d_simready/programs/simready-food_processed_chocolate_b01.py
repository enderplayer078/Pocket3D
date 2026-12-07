import sand3d as s3d


def panel():
    # Measured bottom centres: the body, the overlapping band, and the thin panel.
    base = s3d.at(lower_body(), y=-0.68)
    band = s3d.at(junction_band(), x=-0.39, y=-0.68, z=86)
    upper = s3d.at(upper_panel(), x=-0.3, y=-0.68, z=87)
    return s3d.assembly("panel", base, band, upper)


def lower_body(w=5, d=65.12, h=87):
    body = s3d.box("body", w=w, d=d, h=h)
    s3d.material(body, "plastic", color="#4b2920")
    return s3d.group("lower_body", body)


def junction_band(w=5.685, d=65.12, h=17, front_h=10):
    profile = s3d.poly([(-w/2,0),(w/2,0),(w/2,front_h),(-w/2,h)])
    band = s3d.extrude("band", profile, h=d, on=s3d.Frame(origin=(0,d/2,0), normal=(0,-1,0)))
    s3d.material(band, "plastic", color="#4b2920")
    return s3d.group("junction_band", band)


def upper_panel(w=3.8, d=64, h=62.8, backing=1, pitch=21, row_pitch=29, first_row=19):
    back = s3d.at(s3d.box("back", w=backing, d=d, h=h), x=-(w-backing)/2)
    frames = s3d.grid(nx=3, ny=2, px=pitch, py=row_pitch, on=s3d.Frame(origin=(-w/2+backing,0,first_row+row_pitch/2), normal=(1,0,0), up=(0,0,1)))
    panels = s3d.at(recess_frame(), on=frames)
    body = s3d.join(back, panels)
    s3d.material(body, "plastic", color="#4b2920")
    return s3d.group("upper_panel", body)


def recess_frame(w=20, h=28, relief=2.6, bevel=2, border=3, depth=1.4, overlap=0.2):
    outer = s3d.loft("raised_frame", s3d.station(z=-overlap,w=w,d=h,n=8), s3d.station(z=relief,w=w-bevel,d=h-bevel,n=8))
    tool = s3d.loft("recess", s3d.station(z=relief-depth,w=w-2*border-bevel,d=h-2*border-bevel,n=8), s3d.station(z=relief+overlap,w=w-2*border,d=h-2*border,n=8))
    return s3d.cut(outer, tool)
