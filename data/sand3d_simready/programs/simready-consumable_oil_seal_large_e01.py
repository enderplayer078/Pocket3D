import sand3d as s3d


def stepped_ring():
    body = s3d.at(annular_body(), x=0, y=0, z=0.04)
    return s3d.assembly("stepped_ring", body)


def annular_body(outer_r=22.44, step_r=20.6, cavity_r=19.7, band_inner_r=15.4, collar_r=14.7, foot_r=13.8, crest_r=12.7, bore_r=10.5, h=6.48, band_h=4.85, base_h=2.65, relief_h=2.9, groove_h=4.0, bore_h=4.9, bevel=0.35, rounding=0.15):
    profile = s3d.poly([(bore_r, bevel), (bore_r, bore_h), (crest_r, h), (crest_r+bevel, h), (collar_r, band_h), (collar_r, groove_h), (band_inner_r, groove_h), (band_inner_r, band_h), (step_r-bevel, band_h), (step_r, band_h-bevel), (step_r, base_h), (outer_r-bevel, base_h), (outer_r, base_h-bevel), (outer_r, bevel), (outer_r-bevel, 0), (cavity_r, 0), (cavity_r, relief_h), (foot_r, relief_h), (foot_r, 0), (crest_r, 0)], fillet=rounding)
    body = s3d.revolve("ring", profile)
    s3d.material(body, "steel", color="#b0b0b0")
    return s3d.group("annular_body", body)
