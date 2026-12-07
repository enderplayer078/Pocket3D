import sand3d as s3d

def cradle():
    strip = s3d.at(cradle_strip(), x=-1.4, y=0, z=0)
    tall = s3d.at(tall_fold_support(), x=-1, y=0, z=0)
    shallow = s3d.at(shallow_fold_support(), x=-1.4, y=0, z=0)
    return s3d.assembly('cradle', strip, tall, shallow)

def cradle_strip(w=49, end_w=35, t=1.5, radius=56, cy=22, cz=70, slot_w=9, slot_h=68, notch_w=17):
    bed = sheet('bed', s3d.spline([(-59,44), (11,18), (44,18)]), w=w, t=t)
    rise = sheet('bow', s3d.arc(center=(cy,cz), r=radius, start=-68, end=74), w=end_w, t=t)
    tip = sheet('short_bow', s3d.spline([(-59,44),(-65,51),(-83,76)]), w=end_w, t=t)
    s3d.join(bed, rise, tip)
    slot = s3d.extrude('slot_tool', s3d.rect(w=slot_w,d=slot_h,r=slot_w/2), h=radius)
    slot = s3d.at(slot, y=100,z=67,rx=90)
    notch = s3d.at(s3d.box('notch',w=notch_w,d=radius,h=radius),y=cy,z=115)
    short_notch = s3d.at(s3d.box('short_notch',w=notch_w,d=radius,h=radius),y=-83,z=65)
    s3d.cut(bed,slot,notch,short_notch)
    s3d.material(bed,kind='steel',color='#888888')
    return s3d.group('cradle_strip',bed)

def sheet(name, path, w, t):
    solid = s3d.extrude(name,s3d.stroke(path,t=t),h=w)
    return s3d.at(solid,x=-w/2,rx=90,rz=90)

def tall_fold_support(w=49,t=1.5,opening=29):
    path=s3d.spline([(-55,1),(-93,1),(-97,6),(-95,18),(-85,29),(-70,41),(-60,44),(-52,42)])
    ob=sheet('tall_return',path,w=w,t=t)
    tool=s3d.at(s3d.box('opening',w=opening,d=49,h=31),y=-85,z=-1)
    s3d.cut(ob,tool)
    s3d.material(ob,kind='steel',color='#888888')
    return s3d.group('tall_fold_support',ob)

def shallow_fold_support(w=49,t=1.5,opening=19):
    path=s3d.spline([(33,1),(64,1),(64,4),(57,14),(51,17),(13,17)])
    ob=sheet('shallow_return',path,w=w,t=t)
    tool=s3d.at(s3d.box('opening',w=opening,d=30,h=14),y=65,z=-1)
    s3d.cut(ob,tool)
    s3d.material(ob,kind='steel',color='#888888')
    return s3d.group('shallow_fold_support',ob)
