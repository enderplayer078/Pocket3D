import sand3d as s3d


def socket():
    body = s3d.at(socket_body(), z=0.06)
    return s3d.assembly("socket", body)


def socket_body(d=15.57, h=27.02, neck_d=12.6, shoulder_z=13.25, neck_z=15.15, rim_z=2.7, groove_z=3.4, groove_end=4.7, band_end=5.3, groove_d=14.1, square_d=13.7, hex_d=11.4, transition_z=11.3, corner_r=0.7):
    r = d / 2
    nr = neck_d / 2
    gr = groove_d / 2
    outline = [(0,0),(r,0),(r,rim_z),(gr,groove_z),(gr,groove_end),(r,band_end),(r,shoulder_z),(nr,neck_z),(nr,h),(0,h)]
    body = s3d.revolve("turned_shell", s3d.poly(outline))
    drive_profile = s3d.poly([(square_d/2,0),(0,square_d/2),(-square_d/2,0),(0,-square_d/2)], fillet=corner_r)
    drive = s3d.extrude("square_drive", drive_profile, h=transition_z)
    opening = s3d.extrude("hex_opening", s3d.polygon(n=6, d=hex_d), h=h)
    opening = s3d.at(opening, rz=30, z=transition_z)
    body = s3d.cut(body, drive, opening)
    s3d.material(body, "steel", color="#e6e6e6", roughness=0.35)
    return s3d.group("socket_body", body)
