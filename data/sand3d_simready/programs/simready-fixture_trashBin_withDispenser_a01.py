import sand3d as s3d


def wall_bin():
    panel = s3d.at(back_panel(), x=-35, y=112, z=1.9)
    housing = s3d.at(upper_housing(), x=-34, y=43.5, z=910)
    pocket = s3d.at(lower_pocket(), x=-33.4, y=-34.5, z=2)
    return s3d.assembly("wall_bin", panel, housing, pocket)


def back_panel(w=378, d=10, h=1398):
    panel = s3d.box("back_panel", w=w, d=d, h=h)
    s3d.material(panel, kind="painted_metal", color="#777976")
    return s3d.group("back_panel", panel)


def upper_housing(w=402, d=147, h=490, r=42, rise=90):
    body = s3d.extrude("housing", s3d.rect(w=w, d=d, r=r), h=h)
    tool = s3d.extrude("slope", s3d.poly([(-d/2, 0), (d/2, 0), (-d/2, rise)]), h=w)
    tool = s3d.at(tool, x=-w/2, rx=90, rz=90)
    body = s3d.cut(body, tool)
    s3d.material(body, kind="painted_metal", color="#777976")
    return s3d.group("upper_housing", body)


def lower_pocket(w=430, d=263, h=618, front_r=145, rear_r=30, side_t=20, front_t=6, rear_t=6, floor=8, shift=-17, back_w=378, back_d=35):
    body = pocket_solid("pocket", w=w, d=d, h=h, rf=front_r, rb=rear_r)
    inner = pocket_solid("cavity", w=w-2*side_t, d=d-front_t-rear_t, h=h, rf=front_r-side_t, rb=rear_r)
    inner = s3d.at(inner, y=(front_t-rear_t)/2, z=floor)
    body = s3d.cut(body, inner)
    body = s3d.at(body, y=shift)
    back = s3d.at(s3d.box("rear_wall", w=back_w, d=back_d, h=h), y=shift+d/2+back_d/2-rear_t/2)
    body = s3d.join(body, back)
    s3d.material(body, kind="painted_metal", color="#777976")
    return s3d.group("lower_pocket", body)


def pocket_solid(name, w, d, h, rf, rb):
    outline = s3d.poly([(-w/2+rf, -d/2), (w/2-rf, -d/2), s3d.arc(center=(w/2-rf, -d/2+rf), r=rf, start=-90, end=0), (w/2, d/2-rb), s3d.arc(center=(w/2-rb, d/2-rb), r=rb, start=0, end=90), (-w/2+rb, d/2), s3d.arc(center=(-w/2+rb, d/2-rb), r=rb, start=90, end=180), (-w/2, -d/2+rf), s3d.arc(center=(-w/2+rf, -d/2+rf), r=rf, start=180, end=270)])
    return s3d.extrude(name, outline, h=h)
