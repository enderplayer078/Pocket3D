import sand3d as s3d


def bearing():
    body = s3d.at(ring_body(), x=-0.1176, y=-0.0113, z=0)
    return s3d.assembly("bearing", body)


def ring_body(outer_r=11.66, bore_r=5.8, h=7.193, rim_w=1.0, inner_r=8.85, trough_z=5.85, bottom_z=0.7, inner_face_z=6.8, groove_r=7.4, groove_w=1.0, groove_depth=0.45, bevel=0.25):
    profile = s3d.poly([(bore_r, bevel), (bore_r + bevel, 0), (inner_r, 0), (inner_r, bottom_z), (outer_r-rim_w, bottom_z), (outer_r-rim_w, 0), (outer_r, 0), (outer_r, h-bevel), (outer_r-rim_w, h-bevel), (outer_r-rim_w, trough_z), (inner_r, trough_z), (inner_r, h), (groove_r+groove_w/2, h), (groove_r+groove_w/2, inner_face_z-groove_depth), (groove_r-groove_w/2, inner_face_z-groove_depth), (groove_r-groove_w/2, inner_face_z), (bore_r+bevel, inner_face_z), (bore_r, inner_face_z-bevel)])
    body = s3d.revolve("stepped_races", profile)
    s3d.material(body, kind="steel", color="#888888")
    return s3d.group("ring_body", body)
