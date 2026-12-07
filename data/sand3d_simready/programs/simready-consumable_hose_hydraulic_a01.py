import sand3d as s3d


def bent_hose():
    main = s3d.at(thick_tube(), x=-117, y=-3, z=3)
    collar = s3d.at(transition_collar(), x=1, y=14, z=0.4)
    return s3d.assembly('bent_hose', main, collar)


def thick_tube(diameter=40, bore=32, length=236, rise=27, height=40):
    path = s3d.spline([(-length/2, -rise/2, height/2), (-39, -18, height/2), (40, -7, height/2), (length/2, rise/2+3, height/2)], tangents=((1,-0.18,0),(1,0.46,0)))
    outer = s3d.sweep('hose', s3d.circle(d=diameter), path=path)
    inner = s3d.sweep('bore', s3d.circle(d=bore), path=path)
    solid = s3d.cut(outer, inner)
    s3d.material(solid, kind='rubber', color='#303234')
    return s3d.group('thick_tube', solid)


def transition_collar(diameter=45.2, bore=24, length=12, shoulder=31, shoulder_length=7, angle=65, height=45.2):
    solid = s3d.tube('collar', d=diameter, d_in=bore, h=length)
    rim = s3d.at(s3d.tube('shoulder', d=shoulder, d_in=bore, h=shoulder_length), z=length-1)
    solid = s3d.join(solid, rim)
    solid = s3d.at(solid, x=-length/2, z=height/2, ry=90, rz=25)
    s3d.material(solid, kind='steel', color='#74777a')
    neck = s3d.at(bent_neck(), x=46, y=-4, z=10.6)
    return s3d.group('transition_collar', solid, neck)


def bent_neck(diameter=24, bore=18, height=24):
    path = s3d.spline([(-38,10,height/2), (-8,20,height/2), (14,14,height/2), (41,-10,height/2)], tangents=((1,0.46,0),(0.6,-0.8,0)))
    solid = s3d.sweep('neck', s3d.circle(d=diameter), path=path)
    tool = s3d.sweep('neck_bore', s3d.circle(d=bore), path=path)
    solid = s3d.cut(solid, tool)
    s3d.material(solid, kind='steel', color='#777b7e')
    fitting = s3d.at(end_fitting(), x=55, y=-29, z=-9.5)
    return s3d.group('bent_neck', solid, fitting)


def end_fitting(diameter=43, bore=22, length=47, hex_d=37, band=15, tip_d=38, height=43):
    base = s3d.tube('socket', d=29, d_in=bore, h=length)
    flats = s3d.at(s3d.extrude('flats', s3d.polygon(n=6, d=hex_d), h=20), z=8)
    flats = s3d.hole(flats, d=bore)
    band_ob = s3d.at(s3d.tube('band', d=diameter, d_in=bore, h=band), z=length-band-5)
    tip = s3d.at(s3d.tube('mouth', d=tip_d, d_in=bore, h=10), z=length-10)
    solid = s3d.join(base, flats, band_ob, tip)
    solid = s3d.at(solid, x=-length*0.3, y=length*0.4, z=height/2, ry=90, rz=-53.13)
    s3d.material(solid, kind='brushed_steel', color='#999da0')
    return s3d.group('end_fitting', solid)
