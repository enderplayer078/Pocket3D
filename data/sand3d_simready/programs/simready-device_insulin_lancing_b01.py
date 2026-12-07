import sand3d as s3d


def fluted_shaft():
    # Measured box-bottom placements in the common world frame.
    core = s3d.at(shaft(), x=1.25, y=1.42, z=2.39)
    long = s3d.at(long_sleeve(), x=1.25, y=-17, z=0.29)
    short = s3d.at(short_sleeve(), x=1.25, y=42, z=-0.05)
    return s3d.assembly("fluted_shaft", core, long, short)


def shaft(d=120.1, r=4.9, end_r=4.55, tip_r=2.95, shoulder=23, tip_start=109):
    p = s3d.poly([(0,0),(end_r,0),(end_r,shoulder),(r,shoulder),(r,tip_start-12),(tip_r,tip_start),(tip_r,d),(0,d)])
    solid = s3d.at(s3d.revolve("shaft", p), rx=-90, y=-d/2, z=r)
    s3d.material(solid, "steel", color="#929596", roughness=0.48)
    return s3d.group("shaft", solid)


def long_sleeve(d=44, r=7, collar_r=7.1, broad_r=6.65, end_r=4.9, flute_w=1.1, flute_depth=0.22, flute_count=20, tab_w=2, tab_h=1.3):
    p = s3d.poly([(0,0),(end_r,0),(collar_r,1),(collar_r,2),(broad_r,3),(broad_r,25),(6.1,33),(5.35,39),(end_r,d),(0,d)])
    solid = s3d.revolve("long_sleeve", p)
    outline = s3d.poly([(0,7),(-flute_depth,9),(-flute_depth,25),(6.1-broad_r-flute_depth,33),(5.35-broad_r,39),(5.35-broad_r+flute_depth,39),(flute_depth,25),(flute_depth,7)])
    tool = s3d.at(s3d.extrude("flute",outline,h=flute_w,both=True),rx=90)
    s3d.cut(solid, s3d.at(tool, on=s3d.ring(n=flute_count,r=broad_r)))
    tab = s3d.at(s3d.box("collar_tab", w=tab_w,d=tab_h,h=tab_w), y=broad_r-tab_h/2,z=1)
    s3d.join(solid, tab)
    solid = s3d.at(solid, rx=-90, y=-d/2, z=r)
    s3d.material(solid, "rubber", color="#55595b", roughness=0.7)
    return s3d.group("long_sleeve", solid)


def short_sleeve(d=23, r=7.34, rim_r=7.315, body_r=6.15, tip_r=2.95, flute_w=1.3, flute_depth=0.25, flute_count=12, tab_w=2, tab_h=1.2):
    p = s3d.poly([(0,0),(4.9,0),(rim_r,0.5),(rim_r,1.4),(body_r,2),(body_r,10),(5.3,14),(3.7,18),(tip_r,d),(0,d)])
    solid = s3d.revolve("short_sleeve", p)
    outline = s3d.poly([(0,2),(-flute_depth,4),(-flute_depth,10),(5.3-body_r-flute_depth,14),(3.7-body_r,18),(3.7-body_r+flute_depth,18),(flute_depth,10),(flute_depth,2)])
    tool = s3d.at(s3d.extrude("flute",outline,h=flute_w,both=True),rx=90)
    s3d.cut(solid, s3d.at(tool, on=s3d.ring(n=flute_count,r=body_r)))
    tab = s3d.at(s3d.box("rim_tab",w=tab_w,d=tab_h,h=tab_w), y=-body_r+tab_h/4,z=0.5)
    s3d.join(solid, tab)
    solid = s3d.at(solid, rx=-90, y=-d/2, z=r)
    s3d.material(solid, "rubber", color="#55595b", roughness=0.7)
    return s3d.group("short_sleeve", solid)
