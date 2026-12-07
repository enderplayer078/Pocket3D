import sand3d as s3d


def locker_bench():
    cabinet_placed = s3d.at(cabinet(), y=162, z=390)
    bench_slats_placed = s3d.at(bench_slats(), y=-258, z=390)
    support_frame_placed = s3d.at(support_frame(), x=615)
    support_frame_image = s3d.transform(s3d.copy(support_frame_placed), mirror="x")
    cross_rails_placed = s3d.at(cross_rails(), z=346)
    return s3d.assembly("locker_bench", cabinet_placed, bench_slats_placed, support_frame_placed, support_frame_image, cross_rails_placed)


def cabinet(w=1280, d=500, h=1700):
    solid = s3d.box("cabinet", w=w, d=d, h=h)
    s3d.material(solid, "painted_metal", color="#8c9595")
    return s3d.group("cabinet_group", solid)


def bench_slats(w=1280, d=72, h=33, pitch=124):
    slats = s3d.at(s3d.box("slat", w=w, d=d, h=h), on=s3d.grid(nx=1, ny=3, py=pitch))
    s3d.material(slats, "painted_metal", color="#929897")
    return s3d.group("bench_slats_group", slats)


def support_frame(w=30, d=818, h=390, rail_h=44):
    legs = s3d.at(s3d.box("leg", w=w, d=w, h=h), on=s3d.grid(nx=1, ny=2, py=d-w))
    rail = s3d.at(s3d.box("side_rail", w=w, d=d, h=rail_h), z=h-rail_h)
    solid = s3d.join(rail, legs)
    s3d.material(solid, "painted_metal", color="#646b6c")
    return s3d.group("support_frame_group", solid)


def cross_rails(w=1266, d=825, h=44, t=3, flange_d=30):
    rail = s3d.box("rail_web", w=w, d=t, h=h)
    flange = s3d.at(s3d.box("rail_flange", w=w, d=flange_d, h=t), y=(flange_d-t)/2, z=h-t)
    rail = s3d.join(rail, flange)
    front = s3d.at(rail, y=-(d-t)/2)
    back = s3d.transform(s3d.copy(front), mirror="y")
    s3d.material(front, "painted_metal", color="#646b6c")
    s3d.material(back, "painted_metal", color="#646b6c")
    return s3d.group("cross_rails_group", front, back)
