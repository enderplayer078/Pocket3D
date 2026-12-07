import sand3d as s3d


def takeaway_cup():
    body = s3d.at(cup_body(), z=0)
    cap = s3d.at(lid(), z=154)
    return s3d.assembly("takeaway_cup", body, cap)


def cup_body(bottom_d=69, top_d=86, h=160, t=1, base_h=6):
    r = bottom_d / 2
    rt = top_d / 2
    profile = s3d.poly([(r, 0), (rt, h), (rt-t, h), (r-t, t), (r-3*t, t), (r-6*t, base_h-t), (0, base_h), (0, base_h-t), (r-6*t, base_h-2*t), (r-3*t, 0)])
    body = s3d.revolve("cup_wall", profile)
    s3d.material(body, "plastic", color="#eee9df")
    return s3d.group("cup_body", body)


def lid(d=96.42, h=18.1, t=1, rim_d=86, crown_d=78, crown_z=15, step_z=10):
    r = d/2
    rr = rim_d/2
    rc = crown_d/2
    profile = s3d.poly([(r,0), (rr,step_z), (rr-t,step_z), (rr-2*t,step_z-2*t), (rc,step_z), (rc,crown_z-t), (rc-t,crown_z+ t), (rc-3*t,crown_z+2*t), (0,crown_z+2*t), (0,crown_z+t), (rc-3*t,crown_z+t), (rc-2*t,crown_z), (rc-t,crown_z-t), (rc-t,step_z-t), (rr-2*t,step_z-3*t), (rr-t,step_z-3*t), (r-t,0)])
    cap = s3d.revolve("lid_shell", profile)
    s3d.material(cap, "plastic", color="#262626")
    return s3d.group("lid", cap)
