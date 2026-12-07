import sand3d as s3d


def drum():
    main = s3d.at(body(), z=0)
    cover = s3d.at(lid(), z=330)
    return s3d.assembly("drum", main, cover)


def body(d=280, h=340, bottom_r=10, rib_w=18, rib_h=20, rib_t=2, lower=57, upper=295, count=28):
    solid = s3d.cylinder("drum_wall", d=d, h=h)
    solid = s3d.fillet(solid, r=bottom_r, edges="bottom")
    rib = s3d.box("reinforcing_rib", w=rib_t, d=rib_w, h=rib_h)
    ribs_low = s3d.at(rib, on=s3d.ring(n=count, r=d/2), z=lower)
    ribs_high = s3d.at(s3d.box("upper_rib", w=rib_t, d=rib_w, h=rib_h), on=s3d.ring(n=count, r=d/2), z=upper)
    solid = s3d.join(solid, ribs_low, ribs_high)
    s3d.material(solid, kind="plastic", color="#364b40")
    return s3d.group("body", solid)


def lid(d=280, h=48, channel_w=106, channel_l=250, channel_y=-47, floor=17, front_y=-85, notch_w=68, notch_d=54, notch_y=130, groove_d=263, groove_in=205, groove_depth=5):
    solid = s3d.cylinder("lid", d=d, h=h)
    channel = s3d.at(s3d.extrude("grip_well", s3d.rect(w=channel_w, d=channel_l, r=channel_w/2), h=h), y=channel_y, z=floor)
    front = s3d.at(s3d.box("lower_front", w=d, d=d, h=h), y=front_y-d/2, z=floor)
    notch = s3d.at(s3d.extrude("edge_notch", s3d.rect(w=notch_w, d=notch_d, r=notch_w/4), h=h), y=notch_y, z=floor+5)
    groove = s3d.at(s3d.tube("curved_recess", d=groove_d, d_in=groove_in, h=groove_depth+1), z=h-groove_depth)
    solid = s3d.cut(solid, channel, front, notch, groove)
    solid = s3d.fillet(solid, r=2, edges="top")
    s3d.material(solid, kind="plastic", color="#364b40")
    grip = s3d.at(bridge_grip(), y=24, z=16)
    boss = s3d.at(round_boss(), y=-88, z=10)
    return s3d.group("lid", solid, grip, boss)


def bridge_grip(w=17, d=142, h=40.6, bar=10):
    outline = s3d.poly([(-d/2,0),(-d/2+13,h-bar),(-d/2+27,h),(d/2-23,h),(d/2-11,h-4),(d/2, h-14),(d/2,0),(d/2-17,0),(d/2-17,h-bar),(-d/2+30,h-bar),(-d/2+22,h-bar-6),(-d/2+10,0)])
    solid = s3d.extrude("bridge", outline, h=w, both=True)
    solid = s3d.at(solid, rx=90, rz=90)
    solid = s3d.fillet(solid, r=2)
    s3d.material(solid, kind="plastic", color="#364b40")
    return s3d.group("bridge_grip", solid)


def round_boss(d=60, h=26, recess=24, depth=7, rib_w=5, rib_t=2, count=18):
    solid = s3d.cylinder("cap", d=d-2, h=h)
    solid = s3d.hole(solid, d=recess, depth=depth, on=solid.face("top"))
    ribs = s3d.at(s3d.box("cap_rib", w=rib_t, d=rib_w, h=h-4), on=s3d.ring(n=count, r=d/2-rib_t/2), z=2)
    solid = s3d.join(solid, ribs)
    s3d.material(solid, kind="plastic", color="#364b40")
    return s3d.group("round_boss", solid)
