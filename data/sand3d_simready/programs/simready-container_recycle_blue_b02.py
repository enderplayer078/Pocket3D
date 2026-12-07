import sand3d as s3d


def bin():
    body_placed = s3d.at(body(), z=0)
    lid_placed = s3d.at(lid(), z=660)
    grip = s3d.at(side_grip(), x=305, z=543)
    twin = s3d.transform(s3d.copy(grip), mirror="x")
    return s3d.assembly("bin", body_placed, lid_placed, grip, twin)


def body(r=262, h=690, t=5, foot=228, shoulder=594, base=27, inset=150, low=243, neck=275):
    p = [(0,base), (inset-t,base), (inset,0), (foot,0), (low-t,11), (low,34), (r,shoulder), (neck,600), (neck+t,h), (neck,h), (neck-t,603), (r-t,shoulder), (low-t,30), (foot-9,10), (foot-24,11), (foot-28,base), (inset+8,base), (inset+t,33), (0,33)]
    solid = s3d.revolve("moulded_body", s3d.poly(p))
    s3d.material(solid, "plastic", color="#384b3b", roughness=0.65)
    return s3d.group("body_group", solid)


def lid(r=294, h=89.2, t=4, disk=173, bore=65, plateau=248, shoulder=269, rim_z=27, disk_z=79):
    p = [(bore,h-t-2), (bore,h-t), (bore+t,h), (disk-t-2,h), (disk,disk_z), (plateau,disk_z-1), (shoulder,53), (r-2,51), (r,rim_z), (r-t,rim_z-t), (r-t,18), (r-t-2,17), (r-t-3,29), (r-14,29), (r-14,35), (r-t-1,35), (r-t-1,47), (shoulder-2,50), (plateau-2,disk_z-t), (disk-2,disk_z-3), (disk-t*2,h-t-2)]
    cap = s3d.revolve("stepped_cap", s3d.poly(p))
    bar = s3d.extrude("raised_bar", s3d.slot(l=194, d=26), h=8)
    bar = s3d.fillet(bar, r=4, edges="top")
    bar = s3d.at(bar, y=106, z=h-8)
    cap = s3d.join(cap, bar)
    s3d.material(cap, "plastic", color="#384b3b", roughness=0.6)
    return s3d.group("lid_group", cap)


def side_grip(w=109.4, d=160, h=112, t=4, bar_d=28, span=130):
    profile = s3d.poly([(-w/2,h), (-w/2+18,h), (w/2,23), (w/2,0), (w/2-22,0), (w/2-22,22)])
    support = s3d.extrude("sloping_supports", profile, h=t)
    support = s3d.at(support, rx=90, rz=-24, y=d/2)
    other = s3d.transform(s3d.copy(support), mirror="y")
    cross = s3d.tube("grip_crossbar", d=bar_d, d_in=bar_d-t, h=span)
    cross = s3d.at(cross, rx=90, x=w/2-bar_d/2, y=span/2, z=bar_d/2)
    grip = s3d.join(cross, support, other)
    s3d.material(grip, "plastic", color="#384b3b", roughness=0.65)
    return s3d.group("side_grip_group", grip)
