import sand3d as s3d
import math


def curtain_enclosure():
    back = s3d.at(back_curtain(), x=2200, y=1120, z=50)
    rail = s3d.at(back_rail(), x=2200, y=1105, z=2960)
    first = s3d.at(first_return(), x=610, y=-475, z=50)
    second = s3d.at(second_return(), x=3695, y=-475, z=50)
    return s3d.assembly("curtain_enclosure", back, rail, first, second)


def back_curtain(h=2906, t=16, origin_x=2200, origin_y=1120):
    points = [(705, 1150), (850, 1125), (985, 1235), (1080, 1105), (1220, 1168), (1360, 1128), (1600, 1145), (1965, 1130), (2990, 1075), (3545, 1086), (3710, 975)]
    outline = s3d.spline([(x - origin_x, y - origin_y) for x, y in points])
    sheet = s3d.extrude("back_fabric", s3d.stroke(outline, t=t), h=h)
    s3d.material(sheet, "fabric", color="#d9d9d5")
    return s3d.group("back_curtain", sheet)


def back_rail(w=3094, rise=504, d=36, corner=100, skew=-0.044):
    path = [(-w / 2, -180, d - 5), (-w / 2, -skew * w / 2, d - 5), (w / 2, skew * w / 2, d - 5), (w / 2, -260, d - 5)]
    rail = s3d.wire("back_track", path=path, d=d, fillet=corner)
    tip = s3d.at(s3d.cylinder("suspension", d=d / 3, h=rise), x=-1477, y=-6, z=d - d / 6)
    tip2 = s3d.at(s3d.cylinder("suspension_other", d=d / 3, h=rise * 0.7), x=1473, y=-135, z=d - d / 6)
    arm = s3d.wire("tip_arm", path=[(-w / 2, -6, d), (-1477, -6, d)], d=d / 3)
    arm2 = s3d.wire("other_tip_arm", path=[(w / 2, -135, d), (1473, -135, d)], d=d / 3)
    rail = s3d.join(rail, arm, arm2, tip, tip2)
    s3d.material(rail, "aluminium", color="#c9cccd")
    return s3d.group("back_rail", rail)


def first_return(h=2906, t=16, start=-1938, end=310, pitch=330, amplitude=25, origin_x=610, origin_y=-475):
    pts = []
    for i in range(81):
        y = start + (end - start) * i / 80 - origin_y
        x = 604 - origin_x + 0.044 * (y + origin_y) + amplitude * math.sin((y + origin_y - 82) * 2 * math.pi / pitch)
        pts.append((x, y))
    corner = [(610, 471), (656, 618), (611, 829), (629, 883), (721, 973), (679, 1124), (705, 1150)]
    pts.extend([(x - origin_x, y - origin_y) for x, y in corner])
    solid = s3d.extrude("return_fabric", s3d.stroke(s3d.spline(pts), t=t), h=h)
    s3d.material(solid, "fabric", color="#d9d9d5")
    first_return_rail_placed = s3d.at(first_return_rail(), x=-20, z=2923)
    return s3d.group("first_return", solid, first_return_rail_placed)


def first_return_rail(length=3060, d=36, skew=0.044):
    rail = s3d.wire("return_track", path=[(-length * skew / 2, -length / 2, d / 2), (length * skew / 2, length / 2, d / 2)], d=d)
    s3d.material(rail, "aluminium", color="#969a9b")
    return s3d.group("first_return_rail", rail)


def second_return(h=2906, t=16, start=-2054, end=290, pitch=330, amplitude=23, origin_x=3695, origin_y=-475):
    pts = []
    for i in range(81):
        y = start + (end - start) * i / 80 - origin_y
        x = 0.044 * (y + origin_y) + amplitude * math.sin((y + origin_y + 134) * 2 * math.pi / pitch)
        pts.append((x, y))
    corner = [(3687, 445), (3706, 493), (3786, 563), (3800, 609), (3780, 663), (3697, 716), (3673, 755), (3676, 803), (3729, 909), (3710, 975)]
    pts.extend([(x - origin_x, y - origin_y) for x, y in corner])
    solid = s3d.extrude("return_fabric", s3d.stroke(s3d.spline(pts), t=t), h=h)
    s3d.material(solid, "fabric", color="#d9d9d5")
    second_return_rail_placed = s3d.at(second_return_rail(), x=-10, z=2923)
    return s3d.group("second_return", solid, second_return_rail_placed)


def second_return_rail(length=3060, d=36, skew=0.044):
    rail = s3d.wire("return_track", path=[(-length * skew / 2, -length / 2, d / 2), (length * skew / 2, length / 2, d / 2)], d=d)
    s3d.material(rail, "aluminium", color="#969a9b")
    return s3d.group("second_return_rail", rail)
