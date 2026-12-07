import sand3d as s3d
import math


def panel():
    slab_placed = s3d.at(slab(), x=-65, y=2979)
    upper_frame_placed = s3d.at(upper_frame(), x=-64, y=3355, z=8599)
    vertical_rails_placed = s3d.at(vertical_rails(), x=-64, y=3350, z=100)
    return s3d.assembly("panel", slab_placed, upper_frame_placed, vertical_rails_placed)


def slab(w=6000, d=400, h=11100, turn=-0.25):
    solid = s3d.at(s3d.box("slab", w=w, d=d, h=h), rz=turn)
    s3d.material(solid, "painted_metal", color="#686b68")
    return s3d.group("slab_group", solid)


def upper_frame(w=6000, d=150, h=1900, beam_w=5500, beam_h=300, span=2700, rise=1100, brace=150, end_w=250, link_w=70):
    bars = []
    for z in (50, h-beam_h-50):
        bars.append(s3d.at(s3d.box("beam", w=beam_w, d=d, h=beam_h), z=z))
    length = math.sqrt(span*span+rise*rise)
    angle = math.degrees(math.atan2(span,rise))
    diagonal = s3d.at(s3d.box("diagonal", w=brace, d=d, h=length), z=beam_h+50, ry=angle)
    twin = s3d.transform(s3d.copy(diagonal), mirror="x")
    bars.extend([diagonal,twin])
    for x in (-w/2+end_w/2, w/2-end_w/2):
        bars.append(s3d.at(s3d.box("end_bracket", w=end_w, d=d, h=h), x=x, y=-d/3))
    for x in (-beam_w/20,0,beam_w/20):
        bars.append(s3d.at(s3d.box("upright_link", w=link_w, d=d, h=h-beam_h*2), x=x, z=beam_h))
    for ob in bars:
        s3d.material(ob,"brushed_steel",color="#858984")
    return s3d.group("upper_frame_group", *bars)


def vertical_rails(w=6000, d=330, h=8496, edge_w=290, rail_w=120, rail_d=32, spacing=360):
    solids=[]
    for x in (-w/2+edge_w/2,w/2-edge_w/2):
        solids.append(s3d.at(s3d.box("edge_guide",w=edge_w,d=d,h=h),x=x,y=-5))
    for x in (-spacing,0,spacing):
        solids.append(s3d.at(s3d.box("slender_rail",w=rail_w,d=rail_d,h=h),x=x,y=-155))
    for ob in solids:
        s3d.material(ob,"painted_metal",color="#777b77")
    crossbars_placed = s3d.at(crossbars(), y=-130, z=1316.5)
    return s3d.group("vertical_rails_group", *solids, crossbars_placed)


def crossbars(w=5100, d=30, h=6975, bar_h=25):
    solids=[]
    for z in (0,1900,4400,h-bar_h):
        ob=s3d.at(s3d.box("crossbar",w=w,d=d,h=bar_h),z=z)
        s3d.material(ob,"brushed_steel",color="#858984")
        solids.append(ob)
    return s3d.group("crossbars_group",*solids)
