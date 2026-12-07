import sand3d as s3d


def panel_crate():
    base_placed = s3d.at(base(), z=0)
    side_wall_placed = s3d.at(side_wall(), x=484, z=76)
    side_wall_image = s3d.transform(s3d.copy(side_wall_placed), mirror="x")
    end_walls_placed = s3d.at(end_walls(), z=76)
    lid_placed = s3d.at(lid(), z=1871)
    return s3d.assembly("panel_crate", base_placed, side_wall_placed, side_wall_image, end_walls_placed, lid_placed)


def base(w=994, d=1000, h=80, runner_d=132, deck_z=50):
    deck = s3d.at(s3d.box("bottom_deck", w=w, d=d, h=h-deck_z), z=deck_z)
    runners = s3d.at(s3d.box("runner", w=w, d=runner_d, h=deck_z+1), on=s3d.grid(nx=1, ny=2, py=d-runner_d))
    deck = s3d.join(deck, runners)
    s3d.material(deck, "painted_metal", color="#999b97")
    return s3d.group("base_group", deck)


def side_wall(w=37, d=1000, h=1804, recess=31, panel_w=400, panel_h=820, pitch=470, rise=886, center_z=885):
    wall = s3d.box("side_wall", w=w, d=d, h=h)
    frames = s3d.grid(nx=2, ny=2, px=pitch, py=rise, on=wall.face("+X").move(y=center_z))
    wall = s3d.pocket(wall, s3d.rect(w=panel_w, d=panel_h, r=6), depth=recess, on=frames)
    s3d.material(wall, "painted_metal", color="#999b97")
    return s3d.group("side_wall_group", wall)


def end_walls(w=940, d=1000, h=1804, recess=27, panel_w=380, panel_h=820, pitch=440, rise=886, center_z=885):
    wall = s3d.box("end_walls", w=w, d=d, h=h)
    for side in ("+Y", "-Y"):
        frames = s3d.grid(nx=2, ny=2, px=pitch, py=rise, on=wall.face(side).move(y=center_z))
        wall = s3d.pocket(wall, s3d.rect(w=panel_w, d=panel_h, r=6), depth=recess, on=frames)
    s3d.material(wall, "painted_metal", color="#999b97")
    return s3d.group("end_walls_group", wall)


def lid(w=994, d=1004, h=32, recess=26, panel_w=874, panel_d=408, pitch=470):
    top = s3d.box("lid", w=w, d=d, h=h)
    top = s3d.pocket(top, s3d.rect(w=panel_w, d=panel_d, r=6), depth=recess, on=s3d.grid(nx=1, ny=2, py=pitch, on=top.face("top")))
    s3d.material(top, "painted_metal", color="#999b97")
    return s3d.group("lid_group", top)
