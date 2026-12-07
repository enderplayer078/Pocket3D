import sand3d as s3d


def pen():
    barrel_placed = s3d.at(barrel(), x=-1.5, y=26.7, z=1)
    cap_placed = s3d.at(cap(), x=-1.8, y=-55)
    return s3d.assembly("pen", barrel_placed, cap_placed)


def barrel(w=10, d=133.1, h=10, tip=6):
    solid = s3d.loft("barrel", s3d.station(z=0, w=w, d=h), s3d.station(z=d*0.78, w=w, d=h), s3d.station(z=d*0.91, w=w*0.9, d=h*0.9), s3d.station(z=d, w=tip, d=tip))
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "plastic", color="#353a40")
    return s3d.group("barrel_group", solid)


def cap(w=14.1, d=59.7, h=12.3, tip=6, neck=10):
    solid = s3d.loft("cap", s3d.station(z=0, w=tip, d=tip), s3d.station(z=d*0.18, w=w*0.73, d=h*0.8), s3d.station(z=d*0.43, w=w, d=h), s3d.station(z=d*0.64, w=w, d=h), s3d.station(z=d*0.7, w=neck, d=neck), s3d.station(z=d, w=neck, d=neck))
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "plastic", color="#353a40")
    clip_placed = s3d.at(clip(), x=-6.2, y=18.5, z=4)
    return s3d.group("cap_group", solid, clip_placed)


def clip(w=2.9, d=42, h=4.8):
    solid = s3d.loft("clip", s3d.station(z=0, w=w, d=h), s3d.station(z=d/4, w=w, d=h), s3d.station(z=d*0.94, w=w*0.7, d=h*0.7), s3d.station(z=d, w=w/3, d=h/3))
    solid = s3d.at(solid, rx=-90, y=-d/2, z=h/2)
    s3d.material(solid, "plastic", color="#353a40")
    return s3d.group("clip_group", solid)
