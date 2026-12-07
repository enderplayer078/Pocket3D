import sand3d as s3d


def skillet():
    pan_placed = s3d.at(pan(), z=0)
    handle_placed = s3d.at(handle(), y=-184.8, z=13.6)
    return s3d.assembly("skillet", pan_placed, handle_placed)


def pan(d=233.2, h=28, floor=8):
    profile = s3d.poly(pts=[(0, 0), (62, 1), (100, 2), (109, 5), (113, 9), (d/2, 18), (d/2, h-2), (d/2-0.6, h), (112, h), (107, 12), (104, 10), (51, floor), (0, floor)])
    bowl = s3d.revolve("bowl", profile)
    s3d.material(bowl, kind="aluminium", color="#777777", roughness=0.4)
    return s3d.group("pan_group", bowl)


def handle(w=22, d=147.6, h=19, thickness=12, hole_d=10):
    outline = [(-d/2, 2), (-d/2+6, w), (25, w), (40, 20), (60, w), (d/2, 20)]
    top = [(-d/2, h-3), (-d/2+6, h), (25, h), (40, h-1), (55, h-7), (d/2, h-6)]
    bottom = [(y, z-thickness) for y,z in top]
    grip = s3d.body("grip", plan=outline, top=top, bottom=bottom, n=2)
    s3d.hole(grip, d=hole_d, on=(0, -d/2+16))
    s3d.material(grip, kind="brushed_steel", color="#888888", roughness=0.45)
    return s3d.group("handle_group", grip)
