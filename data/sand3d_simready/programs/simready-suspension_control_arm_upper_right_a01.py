import sand3d as s3d


def link():
    arm = s3d.at(bowed_arm(), z=14)
    ring = s3d.at(ring_end(), x=-9, y=-95)
    peg = s3d.at(peg_end(), x=-27, y=125, z=19)
    return s3d.assembly('link', arm, ring, peg)


def bowed_arm(h=10, channel_w=8, recess=3):
    outline = s3d.poly([(-30,-86), s3d.spline([(-18,-59),(-13,-30),(-13,30),(-16,85),(-23,114)]),(-8,116),s3d.spline([(-8,98),(-2,32),(1,-30),(5,-60),(13,-85)])])
    ob = s3d.extrude('arm', outline, h=h)
    points=[(-1,-67),(-4,-20),(-6,40),(-13,105)]
    channel=s3d.stroke(s3d.spline(points),t=channel_w)
    underside=s3d.stroke(s3d.spline([(x,-y) for x,y in points]),t=channel_w)
    ob=s3d.pocket(ob,channel,depth=recess,on=ob.face('top'))
    ob=s3d.pocket(ob,underside,depth=recess,on=ob.face('bottom'))
    s3d.material(ob, 'steel', color='#77797a')
    return s3d.group('bowed_arm', ob)


def ring_end(r=25.5,h=37,bore=9,edge_r=0.4):
    profile=s3d.poly([(0,0),(10,0),s3d.spline([(15,5),(22,7)]),(23,9),(r,9),(r,28),(23,28),(22,30),s3d.spline([(15,32),(10,h)]),(0,h)])
    ob=s3d.revolve('housing',profile)
    ob=s3d.hole(ob,d=bore)
    ob=s3d.fillet(ob,r=edge_r)
    s3d.material(ob,'steel',color='#77797a')
    return s3d.group('ring_end',ob)


def peg_end(r=19,h=53,peg_r=8,cap_d=24,cap_depth=0.6):
    profile=s3d.poly([(0,0),(12,0),(16,1),(18,3),(18,17),(r,18),(r,29),(peg_r,35),(peg_r,h-2),(peg_r-2,h),(0,h)])
    ob=s3d.revolve('housing',profile)
    ob=s3d.pocket(ob,s3d.circle(d=cap_d),depth=cap_depth,on=ob.face('bottom'))
    ob=s3d.at(ob,ry=90,rz=6)
    s3d.material(ob,'steel',color='#77797a')
    return s3d.group('peg_end',ob)
