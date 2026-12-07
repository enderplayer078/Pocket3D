import sand3d as s3d


def rail_frame():
    lower = s3d.at(lower_rail(), x=-159.8, y=-193.5)
    upper = s3d.at(upper_rail(), x=-159.8, y=-193.5, z=465)
    end = s3d.at(end_upright(), x=-159.8, y=-1085.5)
    upright = s3d.at(plate_upright(), x=-159.8, y=579)
    plate = s3d.at(end_plate(), x=-159.8, y=802.2)
    return s3d.assembly('rail_frame', lower, upper, end, upright, plate)


def lower_rail(w=177, d=1921, h=105, flange=64, web=83, radius=5):
    base = s3d.box('bottom_flange', w=w, d=d, h=flange)
    stem = s3d.at(s3d.box('raised_web', w=web, d=d, h=h-flange+radius), z=flange-radius)
    base = s3d.join(base, stem)
    base = s3d.fillet(base, r=radius, edges='all')
    s3d.material(base, kind='painted_metal', color='#777b7d')
    return s3d.group('lower_rail', base)


def upper_rail(w=177, d=1921, h=105, flange=64, web=83, radius=5):
    stem = s3d.box('upper_web', w=web, d=d, h=h-flange+radius)
    top = s3d.at(s3d.box('top_flange', w=w, d=d, h=flange), z=h-flange)
    stem = s3d.join(stem, top)
    stem = s3d.fillet(stem, r=radius, edges='all')
    s3d.material(stem, kind='painted_metal', color='#777b7d')
    return s3d.group('upper_rail', stem)


def end_upright(w=123, d=137, h=570, web=83, flange=24, radius=3):
    core = s3d.box('end_web', w=web, d=d, h=h)
    cap = s3d.at(s3d.box('end_flange', w=w, d=flange, h=h), y=-(d-flange)/2)
    core = s3d.join(core, cap)
    core = s3d.fillet(core, r=radius, edges='all')
    s3d.material(core, kind='painted_metal', color='#777b7d')
    return s3d.group('end_upright', core)


def plate_upright(w=163, d=376, h=570, web=83, rib=50, pitch=130, rib_center=513, center=579, radius=3):
    core = s3d.box('upright_web', w=web, d=d, h=h)
    ribs = s3d.at(s3d.box('upright_rib', w=w, d=rib, h=h), on=s3d.grid(nx=1, ny=2, py=pitch), y=rib_center+pitch/2-center)
    core = s3d.join(core, ribs)
    core = s3d.fillet(core, r=radius, edges='all')
    s3d.material(core, kind='painted_metal', color='#777b7d')
    return s3d.group('plate_upright', core)


def end_plate(w=396.6, d=80, h=570, radius=5):
    plate = s3d.box('end_plate', w=w, d=d, h=h)
    plate = s3d.fillet(plate, r=radius, edges='all')
    s3d.material(plate, kind='painted_metal', color='#777b7d')
    return s3d.group('end_plate', plate)
