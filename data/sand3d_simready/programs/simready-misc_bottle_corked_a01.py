import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(w=40, h=79, base_r=16, heel_z=5, shoulder_z=63, neck_r=9):
    outline = s3d.poly([(0, 2), (base_r, 0), s3d.spline([(base_r, 0), (19, heel_z), (w/2, 12), (w/2, shoulder_z), (18, 69), (15.5, 72), (11, 75), (neck_r, h-2), (neck_r, h)]), (0, h)])
    body = s3d.revolve("body", outline)
    s3d.material(body, "glass", color="#5b3b22", roughness=0.32)
    neck = s3d.at(ridged_neck(), z=h-2)
    return s3d.group("bottle_body", body, neck)


def ridged_neck(core_d=18, h=24, top_d=14.8, top_h=7, band_d=20.5, band_t=2.4, pitch=4.5, band_z=3):
    core = s3d.cylinder("neck_core", d=core_d, h=h-top_h)
    top = s3d.at(s3d.cylinder("flat_tip", d=top_d, h=top_h+1), z=h-top_h-1)
    bands = []
    for i in range(3):
        band = s3d.at(s3d.torus("neck_band", d=band_d-band_t, d_wire=band_t), z=band_z+i*pitch)
        bands.append(band)
    neck = s3d.join(core, top, bands)
    s3d.material(neck, "glass", color="#5b3b22", roughness=0.32)
    return s3d.group("ridged_neck", neck)
