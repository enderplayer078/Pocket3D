import sand3d as s3d


def container():
    body_placed = s3d.at(body(), z=0)
    lid_placed = s3d.at(lid(), z=93)
    return s3d.assembly("container", body_placed, lid_placed)


def body(bottom_r=46.3, top_r=54, h=96, recess_r=44, recess_h=5):
    solid = s3d.revolve("body", s3d.poly([(0, recess_h), (recess_r, recess_h), (recess_r, 0), (bottom_r, 0), (top_r, h), (0, h)]))
    s3d.material(solid, kind="plastic", color="#eeeeea", roughness=0.45)
    return s3d.group("body_group", solid)


def lid(base_r=55.8, outer_r=57.65, shoulder_r=54, rim_r=52, inner_r=48, h=21.4, step_h=7, shoulder_h=14, center_h=18):
    solid = s3d.revolve("lid", s3d.poly([(0, 0), (base_r, 0), (base_r, step_h), (outer_r, step_h), (base_r, shoulder_h-1), (shoulder_r, shoulder_h), (rim_r, h-1), (rim_r-1, h), (inner_r+1, h), (inner_r, center_h), (0, center_h)]))
    s3d.material(solid, kind="plastic", color="#eeeeea", roughness=0.4)
    return s3d.group("lid_group", solid)
