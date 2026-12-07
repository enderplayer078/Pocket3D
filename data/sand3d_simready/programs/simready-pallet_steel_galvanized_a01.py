import sand3d as s3d


def pallet():
    deck = s3d.at(slatted_deck(), y=1, z=96)
    outer = s3d.at(bearer(), x=559, y=1)
    twin = s3d.transform(s3d.copy(outer), mirror="x")
    middle = s3d.at(central_bearer(), y=1)
    return s3d.assembly("pallet", deck, outer, twin, middle)


def slatted_deck(w=1218, d=1217, h=23, pitch=101.4, t=6.1, rise=12):
    pts = [(-pitch/2, rise), (-pitch/2+12, rise), (-pitch/2+16, 0), (-pitch/2+38, 0), (-pitch/2+42, rise), (-pitch/2+52, rise), (-pitch/2+56, 0), (-pitch/2+78, 0), (-pitch/2+82, rise), (pitch/2, rise)]
    profile = s3d.poly(pts + [(u,v-t) for u,v in reversed(pts)])
    panel = s3d.extrude("corrugated_sheet", profile, h=w)
    panels = s3d.at(panel, on=s3d.grid(nx=1, ny=12, py=pitch), x=-w/2, z=h-rise, rx=90, rz=90)
    s3d.material(panels, "aluminium", color="#929695")
    return s3d.group("slatted_deck", panels)


def bearer(w=98, d=1218, h=108, flange=12, block_w=85, block_d=81, end_pitch=554, t=6.1):
    lower = s3d.box("lower_flange", w=w, d=d, h=flange)
    upper = s3d.at(s3d.copy(lower), z=h-flange)
    blocks = s3d.at(s3d.extrude("upright", s3d.rect(w=block_w, d=block_d, r=t), h=h-2*flange+t), on=s3d.grid(nx=1, ny=3, py=end_pitch), z=flange-t/2)
    solid = s3d.join(lower, upper, blocks)
    s3d.material(solid, "aluminium", color="#929695")
    return s3d.group("bearer", solid)


def central_bearer(w=98, d=1218, h=108):
    solid = bearer(w=w, d=d, h=h)
    rails = s3d.at(bottom_crossrails(), z=0)
    return s3d.group("central_bearer", solid, rails)


def bottom_crossrails(w=1218, d=1205, h=13, rail_d=95, pitch=554, t=6.1):
    rail = s3d.box("crossrail", w=w, d=rail_d, h=t)
    ribs = s3d.at(s3d.box("crossrail_rib", w=w, d=t, h=h), on=s3d.grid(nx=1, ny=3, py=(rail_d-t)/2))
    rail = s3d.join(rail, ribs)
    rails = s3d.at(rail, on=s3d.grid(nx=1, ny=3, py=pitch))
    s3d.material(rails, "aluminium", color="#929695")
    return s3d.group("bottom_crossrails", rails)
