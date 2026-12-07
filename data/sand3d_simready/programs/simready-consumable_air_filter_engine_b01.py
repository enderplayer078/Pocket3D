import sand3d as s3d


def ribbed_panel():
    panel_placed = s3d.at(panel(), x=-1.4, y=0.7, z=-0.3)
    return s3d.assembly("ribbed_panel", panel_placed)


def panel(w=247, d=202, h=29.3, t=1.25, pitch=9.46, crest=3, root=6.5, count=25):
    bed = s3d.box("valleys", w=w, d=d, h=t)
    bed = s3d.at(bed, z=t)
    profile = s3d.poly([(-root/2,0),(-crest/2,h),(crest/2,h),(root/2,0),(root/2-t,0),(crest/2-t,h-t),(-crest/2+t,h-t),(-root/2+t,0)])
    rib = s3d.extrude("fold", profile, h=d)
    ribs = s3d.at(rib, on=s3d.grid(nx=count, px=pitch), y=d/2, z=t, rx=90)
    skin = s3d.join(bed, ribs)
    s3d.material(skin, kind="aluminium", color="#929593")
    rails = s3d.at(edge_rails(), x=0, y=0, z=0)
    return s3d.group("panel_group", skin, rails)


def edge_rails(w=244, d=202, h=31.36, t=2.5):
    rail = s3d.box("end_strip", w=w, d=t, h=h)
    rails = s3d.at(rail, on=s3d.grid(nx=1, ny=2, py=d-t))
    s3d.material(rails, kind="aluminium", color="#929593")
    return s3d.group("edge_rails_group", rails)
