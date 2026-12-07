import sand3d as s3d


def pry_tool():
    grip = s3d.at(handle(), x=42.66, y=49, z=2.5)
    guard = s3d.at(collar(), x=42.66, y=14, z=0.075)
    return s3d.assembly("pry_tool", grip, guard)


def handle(w=21.5, d=61, h=21.5, neck=18.5, shoulder=8, end=2.5):
    sections = [s3d.station(z=0, w=neck, d=neck), s3d.station(z=shoulder/2, w=neck, d=neck), s3d.station(z=shoulder, w=w, d=h, n=2.7)]
    for level in range(2, 8):
        sections.append(s3d.station(z=level*shoulder, w=w, d=h, n=2.9))
    sections.extend([s3d.station(z=d-end, w=w, d=h, n=2.9), s3d.station(z=d-end/2, w=w-end, d=h-end), s3d.station(z=d, w=w/3, d=h/3)])
    solid = s3d.loft("grip", *sections)
    solid = s3d.at(solid, y=-d/2, z=h/2, rx=-90)
    s3d.material(solid, "plastic", color="#282b30")
    return s3d.group("handle_group", solid)


def collar(w=26.35, d=14, h=26.35, front=19, step=2):
    solid = s3d.revolve("rim", s3d.poly([(0,0), (front/2,0), (front/2+step/2,step), (w/2-step/2,d-step*2), (w/2,d-step), (w/2-step/2,d-step/2), (front/2,d), (0,d)]))
    solid = s3d.at(solid, y=-d/2, z=h/2, rx=-90)
    s3d.material(solid, "plastic", color="#36393c")
    shaft_placed = s3d.at(shaft(), y=-58.5, z=10.2)
    return s3d.group("collar_group", solid, shaft_placed)


def shaft(w=8, d=105, h=6):
    solid = s3d.box("shaft", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#989da1")
    blade_placed = s3d.at(blade(), y=-67.7, z=1.2)
    return s3d.group("shaft_group", solid, blade_placed)


def blade(w=17, d=34.4, h=12, root_w=8, root_t=6, tip_w=9, tip_t=1, bend=9):
    solid = s3d.loft("spade", s3d.station(z=0, w=root_w, d=root_t, n=8), s3d.station(z=d*0.3, w=13, d=5, y=2, n=8), s3d.station(z=d/2, w=w, d=4, y=4, n=8), s3d.station(z=d-tip_t, w=tip_w, d=tip_t, y=bend, n=8), s3d.station(z=d, w=tip_w-tip_t, d=tip_t, y=bend, n=8))
    solid = s3d.at(solid, y=d/2, z=root_t/2-1.2, rx=90)
    s3d.material(solid, "steel", color="#989da1")
    return s3d.group("blade_group", solid)
