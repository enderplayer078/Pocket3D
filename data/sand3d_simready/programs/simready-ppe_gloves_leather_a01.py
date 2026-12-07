import sand3d as s3d


def gloves():
    placed = s3d.at(glove(), x=-90, y=0, z=0)
    image = s3d.transform(s3d.copy(placed), mirror="x", x=65, y=-7)
    return s3d.assembly("gloves", placed, image)


def glove(w=94, h=70, wrist_y=-58, palm_y=16, knuckle_y=63, finger_w=30):
    palm = s3d.loft("hand", s3d.station(z=wrist_y, w=w, d=h, y=-h*0.7), s3d.station(z=palm_y, w=w, d=h, y=-h*0.65), s3d.station(z=knuckle_y, w=w, d=finger_w, y=-h*0.65))
    palm = s3d.at(palm, rx=-90)
    palm = s3d.transform(palm, ry=-23, x=h/4, z=palm_y/4)
    fingers = []
    for i, (tip, height) in enumerate([(112,14), (131,24), (148,26), (124,22)]):
        x = (i-1.5)*finger_w
        if i == 0:
            x += finger_w/4
        finger = finger_shape(x=x, start=knuckle_y-finger_w/2, end=tip, shift=x/4, height=height, w=finger_w, base_h=finger_w, base_z=h*0.6+x/3)
        fingers.append(finger)
    thumb = finger_shape(x=w/5, start=wrist_y/2, end=knuckle_y-finger_w/4, shift=w, height=palm_y*0.75, w=w/2, base_h=h*0.75, base_z=h/2)
    hand = s3d.join(palm, fingers, thumb)
    s3d.material(hand, kind="leather", color="#706558")
    sleeve = s3d.at(cuff(), x=-palm_y/2, y=wrist_y-h/2-finger_w/10, z=finger_w/10)
    band = s3d.at(wrist_band(), x=-finger_w/10, y=wrist_y+finger_w/2, z=finger_w/2)
    return s3d.group("glove", hand, sleeve, band)


def finger_shape(x, start, end, shift, height, w, base_h, base_z):
    length = end-start
    solid = s3d.loft("finger", s3d.station(z=start, w=w, d=base_h, x=x, y=-base_z), s3d.station(z=start+length/2, w=w, d=w, x=x+shift*0.65, y=-(base_z*0.75+height/4)), s3d.station(z=end-length/5, w=w*0.75, d=w*0.75, x=x+shift, y=-height), s3d.station(z=end, w=w/4, d=w/4, x=x+shift, y=-height))
    return s3d.at(solid, rx=-90)


def cuff(w=118, d=84, h=72, neck_w=94, t=2, tilt=12, lean=4):
    outer = s3d.loft("cuff", s3d.station(z=-d/2, w=w, d=h), s3d.station(z=d/2, w=neck_w, d=h*0.94, x=lean, y=-lean))
    inner = s3d.loft("interior", s3d.station(z=-d/2-t, w=w-t*2, d=h-t*2), s3d.station(z=d/2+t, w=neck_w-t*2, d=h*0.94-t*2, x=lean, y=-lean))
    outer = s3d.cut(outer, inner)
    outer = s3d.at(outer, rx=-90, z=h*0.55)
    rim = s3d.extrude("rim", s3d.ellipse(w=w+t, d=h+t), h=t)
    rim = s3d.pocket(rim, s3d.ellipse(w=w-t*2, d=h-t*2))
    rim = s3d.at(rim, rx=-90, y=-d/2, z=h*0.55)
    outer = s3d.join(outer, rim)
    outer = s3d.transform(outer, ry=tilt, x=-h/5, z=h/30)
    s3d.material(outer, kind="leather", color="#706558")
    return s3d.group("cuff", outer)


def wrist_band(w=98, h=66, d=28, t=2.5, tab_w=10, tab_h=18, tilt=-23, offset=4):
    band = s3d.extrude("band", s3d.ellipse(w=w, d=h), h=d)
    band = s3d.pocket(band, s3d.ellipse(w=w-t*2, d=h-t*2))
    band = s3d.at(band, rx=-90, y=-d/2+offset, z=h/2)
    band = s3d.transform(band, ry=tilt, x=h/5, z=h/15)
    end = s3d.at(s3d.box("overlap", w=d, d=d/2, h=t), x=w/4, y=offset, z=h)
    tab = s3d.at(s3d.box("tab", w=tab_w, d=t, h=tab_h), x=w/3, y=offset, z=h)
    s3d.material(band, kind="leather", color="#61574c")
    s3d.material(end, kind="leather", color="#61574c")
    s3d.material(tab, kind="leather", color="#61574c")
    return s3d.group("wrist_band", band, end, tab)
