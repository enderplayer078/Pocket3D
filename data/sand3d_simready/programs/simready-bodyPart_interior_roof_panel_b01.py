import sand3d as s3d


def roof_panel():
    panel = s3d.at(crowned_panel(), x=0, y=0, z=0, rz=-1.3)
    lip = s3d.at(side_lip(), x=590, y=0, z=28)
    image = s3d.transform(s3d.copy(lip), mirror="x")
    return s3d.assembly("roof_panel", panel, lip, image)


def crowned_panel(w=1301, d=1782, h=202, t=9, small_w=200, small_d=65, large_w=190, large_d=180, small_y=-100, large_y=745, small_x=5, large_x=20, draft=-0.2):
    core = s3d.loft("crown", s3d.station(z=0, w=w, d=2500, y=-d/5, n=8, taper=draft), s3d.station(z=80, w=1235, d=2150, y=-325, n=6, taper=draft), s3d.station(z=134, w=1087, d=1670, y=-215, n=3), s3d.station(z=171, w=989, d=1174, y=-186, n=3), s3d.station(z=189, w=626, d=794, y=-243, n=2), s3d.station(z=h, w=t, d=t, y=-276, n=2))
    inside = s3d.transform(s3d.copy(core), z=-t)
    skin = s3d.cut(core, inside)
    outline = s3d.at(s3d.extrude("outline", s3d.rect(w-90, d, r=large_d), h=h*2), y=17, z=-t)
    skin = s3d.intersect(skin, outline)
    small_profile = s3d.rect(small_w, small_d, r=small_x)
    large_profile = s3d.rect(large_w, large_d, r=large_x*2)
    small = s3d.extrude("small_surround", s3d.rect(small_w+t*2, small_d+t*2, r=t), h=t)
    small = s3d.pocket(small, small_profile, depth=t*2)
    small = s3d.at(small, x=small_x, y=small_y, z=h-t/2)
    large = s3d.extrude("large_surround", s3d.rect(large_w+t*5, large_d+t*8, r=t), h=t)
    large = s3d.pocket(large, large_profile, depth=t*2)
    large = s3d.at(large, x=large_x, y=large_y, z=80+t*2, rx=-13)
    s3d.pocket(skin, small_profile, on=s3d.Frame(origin=(small_x, small_y, h)), depth=h*2)
    s3d.pocket(skin, large_profile, on=s3d.Frame(origin=(large_x, large_y, h)), depth=h*2)
    s3d.material([skin, small, large], "painted_metal", color="#c0c1c2")
    return s3d.group("crowned_panel", skin, small, large)


def side_lip(w=22, d=1610, h=80, t=9, gap=180):
    strip = s3d.extrude("turned_lip", s3d.poly([(-d/2, 0), (-d/3, h*.65), (0, h), (d/3, h*.65), (d/2, 0), (d/2, t), (d/3, h*.65+t), (0, h+t), (-d/3, h*.65+t), (-d/2, t)]), h=w)
    strip = s3d.at(strip, rx=90, rz=90, x=-w/2)
    notch = s3d.at(s3d.box("break", w=w*2, d=gap, h=h*2), y=0, z=-t)
    strip = s3d.cut(strip, notch)
    s3d.material(strip, "painted_metal", color="#c0c1c2")
    return s3d.group("side_lip", strip)
