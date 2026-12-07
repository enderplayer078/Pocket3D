import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    lid = s3d.at(cap(), z=161)
    return s3d.assembly("bottle", body, lid)


def bottle_body(d=56, h=162, shoulder_z=139, shoulder_top=155, neck_r=15.5, bottom_r=5, ring_r=18, ring_z=156, ring_h=1.4, upper_ring_r=17, upper_ring_z=160):
    r = d / 2
    profile = s3d.poly([(0, 0), (r-bottom_r, 0), s3d.arc(center=(r-bottom_r, bottom_r), r=bottom_r, start=-90, end=0), (r, shoulder_z), s3d.spline([(r, shoulder_z), (27, 146), (24, 151), (ring_r, shoulder_top)], tangents=((0, 1), (-1, 0))), (neck_r, shoulder_top), (neck_r, h), (0, h)])
    body = s3d.revolve("bottle_shell", profile)
    lower = s3d.at(s3d.cylinder("lower_neck_ring", d=ring_r*2, h=ring_h), z=ring_z-ring_h/2)
    upper = s3d.at(s3d.cylinder("upper_neck_ring", d=upper_ring_r*2, h=ring_h), z=upper_ring_z-ring_h/2)
    body = s3d.join(body, lower, upper)
    s3d.material(body, "plastic", color="#ecece7")
    return s3d.group("bottle_body", body)


def cap(d=34, h=18.6, edge_r=0.6, recess_w=4, recess_h=11.5, recess_depth=0.5, recess_count=12):
    lid = s3d.cylinder("lid", d=d, h=h)
    lid = s3d.fillet(lid, r=edge_r)
    tool = s3d.box("upright_recess", w=recess_depth*4, d=recess_w, h=recess_h)
    tools = s3d.at(tool, on=s3d.ring(n=recess_count, r=d/2+recess_depth), z=(h-recess_h)/2)
    lid = s3d.cut(lid, tools)
    s3d.material(lid, "plastic", color="#34373b")
    return s3d.group("cap", lid)
