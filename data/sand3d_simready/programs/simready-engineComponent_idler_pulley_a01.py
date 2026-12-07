import sand3d as s3d


def wheel():
    # Measured common axis and bottom elevations of the shell, head pad, and shaft.
    body = s3d.at(wheel_body(), x=0.66, y=0.13, z=23.15)
    head = s3d.at(hex_head(), x=0.66, y=0.13, z=36.7)
    shaft = s3d.at(axle(), x=0.66, y=0.13, z=0.07)
    return s3d.assembly("wheel", body, head, shaft)


def wheel_body(radius=30, h=22, shoulder=5, wall=2.5, floor_r=15, slope_r=17, rim_r=22.5, floor_z=14, under_z=10, step_z=13):
    profile = s3d.poly([(radius, 0), (radius, h-shoulder), s3d.arc(center=(radius-shoulder, h-shoulder), r=shoulder, start=0, end=180), (slope_r, h-shoulder), (floor_r, floor_z), (0, floor_z), (0, under_z), (floor_r, under_z), (slope_r, step_z), (rim_r, step_z), (rim_r, h-shoulder+1), s3d.arc(center=(radius-shoulder, h-shoulder+1), r=wall, start=180, end=0), (radius-wall, 0)])
    body = s3d.revolve("wheel_shell", profile)
    s3d.material(body, "rubber", color="#303033")
    return s3d.group("wheel_body", body)


def hex_head(pad_d=17, pad_h=1, head_d=13.86, head_h=5, bevel=0.8):
    pad = s3d.cylinder("pad", d=pad_d, h=pad_h)
    head = s3d.extrude("head", s3d.polygon(n=6, d=head_d), h=head_h)
    head = s3d.chamfer(head, d=bevel, edges="top")
    head = s3d.at(head, z=pad_h-bevel/4)
    pad = s3d.join(pad, head)
    s3d.material(pad, "steel", color="#93969a")
    return s3d.group("hex_head", pad)


def axle(d=7, h=37, collar_d=8, collar_h=1.5, collar_z=3):
    shaft = s3d.cylinder("shaft", d=d, h=h)
    collar = s3d.at(s3d.cylinder("collar", d=collar_d, h=collar_h), z=collar_z)
    shaft = s3d.join(shaft, collar)
    s3d.material(shaft, "steel", color="#93969a")
    return s3d.group("axle", shaft)