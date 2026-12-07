import sand3d as s3d


def can():
    body = s3d.at(can_body(), z=0.3)
    top = s3d.at(lid(), z=36.8)
    return s3d.assembly("can", body, top)


def can_body(d=84.5, h=37, lip=1.2, inset=1.5):
    body = s3d.revolve("body", s3d.poly([(0,inset),(d/2-lip,inset),(d/2-lip,0),(d/2,0),(d/2,h),(0,h)]))
    s3d.material(body, "aluminium", color="#999b9c")
    return s3d.group("can_body", body)


def lid(d=85, h=3.5, t=1, ring_pitch=7.3, ring_start=24, relief=0.45, ring_width=2.2, roll=0.45):
    plate = s3d.cylinder("lid_plate", d=d-t*2, h=t)
    for diameter in (ring_start*2, ring_start*2+ring_pitch*2, ring_start*2+ring_pitch*4):
        bead = s3d.revolve("pressed_ring", s3d.poly([(diameter/2-ring_width,t/2),(diameter/2,t+relief),(diameter/2+ring_width,t/2)]))
        plate = s3d.join(plate, bead)
    rim = s3d.revolve("rolled_seam", s3d.poly([(d/2-t*2,0),(d/2,0),(d/2,h),(d/2-t,h),(d/2-t,t)]))
    rim = s3d.fillet(rim, r=roll, edges="all")
    plate = s3d.join(plate, rim)
    s3d.material(plate, "aluminium", color="#a3a5a6")
    tab = s3d.at(pull_tab(), y=-1, z=t/2)
    return s3d.group("lid", plate, tab)


def pull_tab(w=32, d=20, h=1.1, small=9, large_w=12, large_d=13, pitch=16):
    tab = s3d.extrude("tab", s3d.rect(w=w, d=d, r=d/2), h=h)
    tab = s3d.hole(tab, d=small, on=(pitch/2,0))
    tab = s3d.pocket(tab, s3d.rect(w=large_w, d=large_d, r=large_w/3), on=tab.face("top").move(x=-pitch/2), depth=h*2)
    s3d.material(tab, "aluminium", color="#acadae")
    return s3d.group("pull_tab", tab)
