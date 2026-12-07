import sand3d as s3d


def dropper_bottle():
    body = s3d.at(bottle_body(), z=0)
    upper = s3d.at(neck(), z=42)
    return s3d.assembly("dropper_bottle", body, upper)


def bottle_body(d=50, h=42, wall=3, base=6):
    r = d / 2
    solid = s3d.revolve("bottle", s3d.poly([(0,0.3),(r-2,0.3),(r-0.4,1.5),(r,3),(r,33),(r-1,37),(17,h),(17,h+1),(13,h+1),(13,h),(r-wall,33),(r-wall,base+1),(r-wall-1,base),(0,base)]))
    s3d.material(solid, "glass", color="#59321b")
    return s3d.group("bottle_body", solid)


def neck(d=32, h=14, wall=3, ring_d=36):
    r = d/2
    solid = s3d.revolve("neck", s3d.poly([(r-wall,0),(r+1,0),(r+1,3),(ring_d/2,4),(ring_d/2,5),(r+1,5.5),(r,6),(r,7),(r+1,8),(r+1,9),(r,9.5),(r,11),(r+1,12),(r+1,h),(r-wall,h)]))
    s3d.material(solid, "glass", color="#59321b")
    cover = s3d.at(cap(), z=11)
    return s3d.group("neck", solid, cover)


def cap(d=36, h=16, wall=1.5, roof=5, stem_d=9, stem_bottom=-35):
    r = d/2
    solid = s3d.revolve("cap", s3d.poly([(0,stem_bottom),(2,stem_bottom),(3,stem_bottom+3),(stem_d/2,-5),(4,h-roof),(r-wall,h-roof),(r-wall,0),(r-0.5,0),(r,1),(r,h-1),(r-1,h),(0,h)]))
    s3d.material(solid, "plastic", color="#191919")
    bulb = s3d.at(dropper_tip(), z=h-1)
    return s3d.group("cap", solid, bulb)


def dropper_tip(d=18, h=24.3):
    r = d/2
    solid = s3d.revolve("bulb", s3d.poly([(0,0),(r,0),(r,1),(r-0.5,3),(r-1,6),(r-1,17),(r-1.5,20),(r-3,22.5),(r-5,23.8),(0,h)]))
    s3d.material(solid, "rubber", color="#292929")
    return s3d.group("dropper_tip", solid)
