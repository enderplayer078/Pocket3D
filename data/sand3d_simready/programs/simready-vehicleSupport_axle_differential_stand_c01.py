import sand3d as s3d


def axle_stand():
    base = s3d.at(tripod_base(), x=1, y=34.5)
    top = s3d.at(telescoping_saddle(), x=1, y=-1, z=200)
    s3d.joint("joint_top_01_joint_00", top, on=s3d.local(base, x=0, y=-35.5, z=500), kind="prismatic", axis="+Z", range=(-135.3, 0))
    return s3d.assembly("axle_stand", base, top)


def tripod_base(post_d=50, post_h=350, wall=3, foot_d=70, foot_t=5, leg_w=42, leg_d=40, leg_h=280, leg_t=2, radius=142, tilt=29, foot_w=58, foot_depth=63, brace_h=14, brace_t=2, brace_z=18, loop_d=13, loop_r=23, loop_z=304, rod_l=88, offset=35.5):
    sleeve = s3d.tube("sleeve", d=post_d, d_in=post_d-2*wall, h=post_h)
    base = s3d.cylinder("centre_foot", d=foot_d, h=foot_t)
    collar = s3d.at(s3d.tube("lower_collar", d=post_d+2*wall, d_in=post_d-2*wall, h=brace_h), z=foot_t)
    rim = s3d.at(s3d.tube("top_collar", d=post_d+wall, d_in=post_d-2*wall, h=wall), z=post_h-wall)
    channel = make_channel(w=leg_w, d=leg_d, h=leg_h, t=leg_t)
    channel = s3d.at(channel, rx=tilt, rz=-90)
    legs = s3d.at(channel, on=s3d.ring(n=3, r=radius, start=90))
    foot = s3d.at(s3d.extrude("foot", s3d.rect(w=foot_w, d=foot_depth, r=foot_depth/5), h=foot_t), rz=-90)
    feet = s3d.at(foot, on=s3d.ring(n=3, r=radius, start=90))
    brace = s3d.at(s3d.box("brace", w=brace_t, d=radius, h=brace_h), y=-radius/2, z=brace_z)
    brace = s3d.transform(brace, rz=-90)
    braces = s3d.at(brace, on=s3d.ring(n=3, r=radius, start=90))
    loop = s3d.wire("retaining_loop", s3d.arc(center=(0, 0), r=loop_r, start=90, end=270), d=loop_d)
    loop = s3d.at(loop, ry=90, rz=90, y=-post_d/2, z=loop_z)
    rod = s3d.at(s3d.cylinder("locking_rod", d=loop_d, h=rod_l), rx=90, y=rod_l-post_d/2, z=loop_z-loop_r)
    pin = s3d.at(s3d.cylinder("upper_pin", d=loop_d, h=rod_l-wall*8), rx=90, y=post_d/2+loop_d, z=loop_z+loop_r)
    group = s3d.group("tripod_base", sleeve, base, collar, rim, legs, feet, braces, loop, rod, pin)
    s3d.material(group, kind="painted_metal", color="#505552")
    return s3d.group("fixed_body", s3d.transform(group, y=-offset))


def make_channel(w, d, h, t):
    outer = s3d.extrude("leg", s3d.rect(w=w, d=d, r=d/4), h=h)
    inner = s3d.at(s3d.extrude("channel_void", s3d.rect(w=w-2*t, d=d, r=d/4-t), h=h+2*t), y=-t, z=-t)
    return s3d.cut(outer, inner)


def telescoping_saddle(post_d=42, wall=3, post_h=300, w=60, d=97, rise=18, sheet=5, hole_d=13, hole_pitch=45, hole_z=149):
    post = s3d.tube("sliding_post", d=post_d, d_in=post_d-2*wall, h=post_h)
    holes = s3d.grid(nx=1, ny=3, py=hole_pitch, on=s3d.local(post, y=-post_d/2, z=hole_z+hole_pitch, rx=90))
    post = s3d.hole(post, d=hole_d, on=holes)
    profile = s3d.poly([(-d/2, rise-sheet), (-d/2+sheet, rise), (-d/2+rise, sheet), (d/2-rise, sheet), (d/2-sheet, rise), (d/2, rise-sheet), (d/2-rise+sheet, 0), (-d/2+rise-sheet, 0)])
    saddle = s3d.at(s3d.extrude("saddle", profile, h=w), rx=90, rz=90, x=-w/2, z=post_h)
    group = s3d.group("telescoping_saddle", post, saddle)
    s3d.material(group, kind="painted_metal", color="#505552")
    return group
