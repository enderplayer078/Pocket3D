import sand3d as s3d


def inline_connector():
    body = s3d.at(barrel(), y=-1.05, z=-0.26)
    stem = s3d.at(slender_shaft(), x=-25.43, y=-6.46, z=3.53)
    nose = s3d.at(thick_shaft(), x=25.43, y=4.36, z=4.03)
    neck = s3d.at(side_neck(), x=15.9, y=-9.8, z=5.83)
    return s3d.assembly('inline_connector', body, stem, nose, neck)


def barrel(h=20.58, angle=12, root=-14, shoulder=-8, collar=-5, crown=6, tip=17, core=5, recess=6.4, notch_w=3, notch_d=2, count=6):
    profile = s3d.poly([(0,root),(5.5,root),(7,root+2),(7.5,shoulder),(h/2,shoulder),(h/2,collar),(9.5,collar),(9.8,crown),(8.4,crown+1),(8.1,tip-1),(8.5,tip-1),(8.5,tip),(0,tip)])
    solid = s3d.revolve('barrel', profile)
    left = s3d.revolve('root_recess', s3d.poly([(core,root-1),(recess,root-1),(recess,-3),(core,-3)]))
    right = s3d.revolve('nose_recess', s3d.poly([(core,2),(recess,2),(recess,tip+1),(core,tip+1)]))
    solid = s3d.cut(solid, left, right)
    tool = s3d.box('shoulder_notch', w=notch_w, d=notch_d, h=tip-crown-3)
    tools = s3d.at(tool, on=s3d.ring(n=count, r=8.3), z=crown+1)
    solid = s3d.cut(solid, tools)
    solid = s3d.at(solid, ry=90, rz=angle, z=h/2)
    s3d.material(solid, 'plastic', color='#34383b')
    return s3d.group('barrel_group', solid)


def slender_shaft(h=13, angle=12, start=-13, step=-5, root=14, r=3.5, bore=4.8):
    profile = s3d.poly([(0,start),(3.3,start),(3.7,start+0.5),(3.7,step),(r,step),(r,9),(4.5,10),(5.5,10.5),(5.5,12),(h/2,12),(h/2,root),(0,root)])
    solid = s3d.revolve('slender_shaft', profile)
    solid = s3d.hole(solid, d=bore, on=solid.face('bottom'), depth=h/3)
    solid = s3d.at(solid, ry=90, rz=angle, z=h/2)
    s3d.material(solid, 'plastic', color='#34383b')
    return s3d.group('slender_shaft_group', solid)


def thick_shaft(h=12, angle=12, root=-10, step=-2, ring=5, tip=10, r=5, bore=6):
    profile = s3d.poly([(0,root),(r,root),(r,step-1),(h/2,step),(h/2,step+1),(r,step+1),(r,ring),(5.5,ring),(5.5,6.5),(r,6.5),(r,8),(4,8),(4,tip),(0,tip)])
    solid = s3d.revolve('thick_shaft', profile)
    solid = s3d.hole(solid, d=bore, on=solid.face('top'), depth=tip)
    solid = s3d.at(solid, ry=90, rz=angle, z=h/2)
    s3d.material(solid, 'plastic', color='#34383b')
    return s3d.group('thick_shaft_group', solid)


def side_neck(w=8, length=15, h=4.8, angle=-48, t=1.2, dx=2, dy=-1.5, base=3.6):
    web = s3d.box('web', w=length, d=w, h=t)
    rail = s3d.at(s3d.box('edge_rail', w=length, d=t, h=h), y=(w-t)/2, z=-(h-t)/2)
    other = s3d.at(s3d.copy(rail), y=-(w-t)/2)
    solid = s3d.join(web, rail, other)
    solid = s3d.at(solid, rz=angle, x=dx, y=dy, z=base)
    s3d.material(solid, 'plastic', color='#34383b')
    side_tube_placed = s3d.at(side_tube(), x=8.1, y=-6.6, z=-1)
    return s3d.group('side_neck_group', solid, side_tube_placed)


def side_tube(d=10, length=16, angle=-47, wall=1):
    solid = s3d.cylinder('side_tube', d=d, h=length)
    solid = s3d.fillet(solid, r=0.4)
    solid = s3d.hole(solid, d=d-2*wall, on=solid.face('bottom'), depth=length-wall)
    solid = s3d.at(solid, ry=90, rz=angle, x=0.9-length/2*0.682, y=-0.2+length/2*0.7314, z=d/2)
    s3d.material(solid, 'plastic', color='#34383b')
    return s3d.group('side_tube_group', solid)
