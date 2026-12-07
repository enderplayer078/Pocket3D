import sand3d as s3d


def sink():
    flange_placed = s3d.at(flange(), z=219.9)
    bowl_placed = s3d.at(bowl(), y=-167)
    companion_bowl_placed = s3d.at(companion_bowl(), y=167)
    return s3d.assembly("sink", flange_placed, bowl_placed, companion_bowl_placed)


def flange(w=490.8, d=719.9, h=5, opening_w=416, opening_d=310, corner=50, pitch=334):
    plate = s3d.extrude("flange", s3d.rect(w=w, d=d, r=12), h=h)
    s3d.pocket(plate, s3d.rect(w=opening_w, d=opening_d, r=corner), depth=h*2, on=s3d.grid(nx=1, ny=2, py=pitch, on=plate.face("top")))
    s3d.material(plate, "brushed_steel", color="#e6e6e6")
    return s3d.group("flange_group", plate)


def bowl(w=426, d=322, h=188, bottom=32, corner=52, bend=32, wall=5, drain_d=110, rim_d=146, throat_d=77, drain_x=2, drain_y=33):
    basin = s3d.extrude("basin", s3d.rect(w=w, d=d, r=corner), h=h)
    s3d.fillet(basin, r=bend, edges="bottom")
    s3d.shell(basin, t=wall, open="top")
    basin = s3d.at(basin, z=bottom)
    s3d.hole(basin, d=drain_d, on=s3d.Frame(origin=(drain_x, drain_y, bottom+wall)))
    recess = s3d.at(drain_recess(d=drain_d, rim=rim_d, throat=throat_d, h=bottom, t=wall), x=drain_x, y=drain_y)
    s3d.join(basin, recess)
    s3d.material(basin, "brushed_steel", color="#e6e6e6")
    return s3d.group("bowl_group", basin)


def drain_recess(d, rim, throat, h, t):
    return s3d.revolve("drain_recess", s3d.poly(pts=[(rim/2,h), (d/2,h-t), (d/2,h/2), (throat/2,0), (throat/2,t), (d/2-t,h/2+t), (d/2-t,h+t), (rim/2,h+t)]))


def companion_bowl(w=426, d=322, h=188, bottom=32, corner=52, bend=32, wall=5, drain_d=110, rim_d=146, throat_d=77, drain_x=2, drain_y=-33):
    basin = s3d.extrude("basin", s3d.rect(w=w, d=d, r=corner), h=h)
    s3d.fillet(basin, r=bend, edges="bottom")
    s3d.shell(basin, t=wall, open="top")
    basin = s3d.at(basin, z=bottom)
    s3d.hole(basin, d=drain_d, on=s3d.Frame(origin=(drain_x, drain_y, bottom+wall)))
    recess = s3d.at(companion_drain(d=drain_d, rim=rim_d, throat=throat_d, h=bottom, t=wall), x=drain_x, y=drain_y)
    s3d.join(basin, recess)
    s3d.material(basin, "brushed_steel", color="#e6e6e6")
    return s3d.group("companion_bowl_group", basin)


def companion_drain(d, rim, throat, h, t):
    return s3d.revolve("drain_recess", s3d.poly(pts=[(rim/2,h), (d/2,h-t), (d/2,h/2), (throat/2,0), (throat/2,t), (d/2-t,h/2+t), (d/2-t,h+t), (rim/2,h+t)]))
