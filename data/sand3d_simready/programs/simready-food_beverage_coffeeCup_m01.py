import sand3d as s3d


def travel_cup():
    body = s3d.at(cup_body(), z=0)
    cap = s3d.at(lid(), z=129)
    return s3d.assembly("travel_cup", body, cap)


def cup_body(base_r=31, top_r=41, h=137, wall=1.5, floor=8, recess=6):
    profile = s3d.poly([(base_r, 0), (top_r, h), (top_r-wall, h), (base_r-wall, floor), (0, floor), (0, recess), (base_r-wall*2, recess), (base_r-wall, 0)])
    body = s3d.revolve("cup", profile)
    s3d.material(body, "plastic", color="#34383a", roughness=0.4)
    return s3d.group("cup_body", body)


def lid(r=44.25, rim_r=41, inner_r=33.5, h=28.5, band_h=8, top_z=25, disk_z=19, t=1):
    profile = s3d.poly([(r-t,0), (r, t), (r-t,4), (r,band_h), (r-2*t,band_h+2*t), (rim_r,top_z), (rim_r-t,top_z+t), (inner_r+t,top_z+t), (inner_r,disk_z), (0,disk_z), (0,disk_z-t), (inner_r-t,disk_z-t), (inner_r,top_z), (rim_r-t,top_z), (r-3*t,band_h+2*t), (r-t,band_h), (r-2*t,4), (r-2*t,t)])
    cap = s3d.revolve("lid_shell", profile)
    s3d.material(cap, "plastic", color="#242729", roughness=0.32)
    return s3d.group("lid", cap)
