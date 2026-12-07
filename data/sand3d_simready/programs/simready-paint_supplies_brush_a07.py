import sand3d as s3d


def rod():
    main = s3d.at(shaft(), x=6.467, y=14.079, z=0)
    return s3d.assembly("rod", main)


def shaft(d=243.5, diameter=5.4, end_d=4.0, h=5.49, transition=8.0):
    neck = s3d.loft("neck", s3d.station(z=0, w=5.902, d=2.2), s3d.station(z=transition, w=diameter, d=diameter))
    core = s3d.at(s3d.cone("round_shaft", d=diameter, h=d-transition, d2=end_d), z=transition)
    solid = s3d.join(neck, core)
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "steel", color="#b8b8b8")
    tip = s3d.at(flattened_tip(), y=-128.6, z=1.687)
    return s3d.group("shaft", solid, tip)


def flattened_tip(w=5.902, d=16.3, h=2.2):
    solid = s3d.extrude("flat_tip", s3d.ellipse(w=w, d=h), h=d)
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "steel", color="#999999")
    return s3d.group("flattened_tip", solid)
