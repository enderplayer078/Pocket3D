import sand3d as s3d


def mug():
    body = s3d.at(cup(), z=0.1)
    grip = s3d.at(handle(), y=-82, z=23)
    return s3d.assembly("mug", body, grip)


def cup(h=107.8, lip=48, base=21, floor=5, inner_base=17):
    outline = s3d.poly([(0, 0), (base, 0), s3d.spline([(base, 0), (35, 5), (45, 12), (55, 25), (62, 39), (63.25, 50), (61, 69), (55, 97), (52, 105), (lip, h), (lip-1, h-1)]), (49, 72), (37, 18), (inner_base, floor), (0, floor)])
    body = s3d.revolve("ceramic_cup", outline)
    s3d.material(body, kind="ceramic", color="#dedbd4")
    return s3d.group("cup", body)


def handle(diameter=8, center_y=-82, bottom=23, root_d=15, root_length=13):
    path = s3d.spline([(0, -58-center_y, 85-bottom), (0, -85-center_y, 87-bottom), (0, -104-center_y, 80-bottom), (0, -107-center_y, 66-bottom), (0, -103-center_y, 44-bottom), (0, -94-center_y, 33-bottom), (0, -82-center_y, 31-bottom), (0, -60-center_y, 36-bottom)], loop=True)
    grip = s3d.wire("loop", path=path, d=diameter)
    upper = s3d.at(s3d.cone("upper_root", d=diameter, d2=root_d, h=root_length), y=-70-center_y, z=86-bottom, rx=-90)
    lower = s3d.at(s3d.cone("lower_root", d=diameter, d2=root_d, h=root_length), y=-71-center_y, z=34-bottom, rx=-90)
    grip = s3d.join(grip, upper, lower)
    s3d.material(grip, kind="ceramic", color="#dedbd4")
    return s3d.group("handle", grip)
