import sand3d as s3d


def curtain_enclosure():
    """The whole curtain_enclosure: its base and the parts on it, in the world, in millimetres."""
    overhead_rail_placed = s3d.at(overhead_rail(), x=1568, z=2962)
    corner_curtain_placed = s3d.at(corner_curtain(), x=1587, y=-787, z=44)
    gathered_curtain_placed = s3d.at(gathered_curtain(), x=440, y=1545, z=44)
    return s3d.assembly("curtain_enclosure", overhead_rail_placed, corner_curtain_placed, gathered_curtain_placed)


def overhead_rail(w=3136, d=3122, h=542, diameter=36, bend=160, stem_d=8):
    x0 = -w/2+diameter/2
    x1 = w/2-diameter/2
    y = (d-diameter)/2
    rail = s3d.wire("rail", [(x0,-y,diameter/2), (x1,-y,diameter/2), (x1,y,diameter/2), (x0,y,diameter/2)], d=diameter, fillet=bend)
    stem = s3d.at(s3d.cylinder("suspension", d=stem_d, h=h-diameter/2), x=x1-bend/2, y=y-bend/2, z=diameter/2)
    other = s3d.transform(s3d.copy(stem), mirror="y")
    s3d.material(rail, "chrome", color="#999999")
    s3d.material(stem, "chrome", color="#999999")
    s3d.material(other, "chrome", color="#999999")
    return s3d.group("overhead_rail", rail, stem, other)


def corner_curtain(w=3174, d=1816, h=2908, t=16, cx=1587, cy=-787):
    path = s3d.spline([(21,-1581), (1050,-1543), (2360,-1545), (2682,-1615), (2840,-1482), (3005,-1530), (3147,-1346), (3085,-1082), (3133,-624), (3095,-170), (3112,90)])
    sheet = s3d.at(s3d.extrude("continuous_pleated_sheet", s3d.stroke(path, t=t), h=h), x=-cx, y=-cy)
    s3d.material(sheet, "fabric", color="#858580")
    return s3d.group("corner_curtain", sheet)


def gathered_curtain(w=680, d=220, h=2908, t=15):
    a = (d-t)/2
    path = s3d.spline([(-w/2,a), (-w/3,-a), (-w/6,a), (0,-a), (w/6,a), (w/3,-a), (w/2,a)])
    sheet = s3d.extrude("gathered_pleated_sheet", s3d.stroke(path, t=t), h=h)
    s3d.material(sheet, "fabric", color="#858580")
    return s3d.group("gathered_curtain", sheet)
