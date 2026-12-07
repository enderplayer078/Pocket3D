import sand3d as s3d

def hose():
    tube = s3d.at(bent_tube(), x=-91, y=4, z=7.73)
    return s3d.assembly('hose', tube)

def bent_tube(d=30, end_d=24, cx=-91, cy=4, zc=15):
    pts = [(32,-49),(0,-52),(-118,-56),(-184,-46),(-214,-8),(-185,30),(-120,49),(-38,61)]
    path = s3d.spline([(x-cx,y-cy,zc) for x,y in pts])
    main = s3d.wire('hose_body', path, d=d)
    a = s3d.wire('connector_tail', s3d.spline([(x-cx,y-cy,zc) for x,y in [(-38,61),(10,61),(38,55),(55,43)]]), d=end_d)
    b = s3d.wire('mouth_tail', s3d.spline([(x-cx,y-cy,zc) for x,y in [(32,-49),(62,-51),(87,-70),(107,-98)]]), d=end_d)
    s3d.join(main,a,b)
    s3d.material(main, 'rubber', color='#303236')
    collar = s3d.at(swaged_collar(), x=-38-cx,y=61-cy,z=zc-18)
    crimp = s3d.at(crimp_collar(), x=32-cx,y=-49-cy,z=zc-18.5)
    connector = s3d.at(faceted_connector(), x=68-cx,y=32-cy,z=zc-22.5)
    mouth = s3d.at(round_mouth(), x=107-cx,y=-98-cy,z=zc-16)
    return s3d.group('bent_tube',main,collar,crimp,connector,mouth)

def swaged_collar(length=38, diameter=36, neck=30, rim=2):
    shape=s3d.revolve('swage',s3d.poly([(0,0),(neck/2,0),(diameter/2,rim),(diameter/2,rim*2),(diameter/2-rim,rim*3),(diameter/2-rim,length-rim*3),(diameter/2,length-rim*2),(diameter/2,length-rim),(neck/2,length),(0,length)]))
    shape=s3d.at(shape, x=-length/2,z=diameter/2,ry=90)
    s3d.material(shape,'steel',color='#96999b')
    return s3d.group('swaged_collar',shape)

def crimp_collar(length=26,diameter=37,neck=30,rim=2):
    shape=s3d.revolve('crimp',s3d.poly([(0,0),(neck/2,0),(diameter/2,rim),(diameter/2,length-rim),(neck/2,length),(0,length)]))
    shape=s3d.at(shape,x=-length/2,z=diameter/2,ry=90,rz=4)
    s3d.material(shape,'steel',color='#96999b')
    return s3d.group('crimp_collar',shape)

def faceted_connector(diameter=45,length=42,lip_d=39,lip_l=21,bore=29,angle=48):
    nut=s3d.extrude('hex_nut',s3d.polygon(n=6,d=diameter),h=length)
    lip=s3d.at(s3d.cylinder('lip',d=lip_d,h=lip_l),z=length-1)
    s3d.join(nut,lip)
    s3d.hole(nut,d=bore,depth=lip_l,on=nut.face('top'))
    nut=s3d.at(nut,z=-(length+lip_l)/2)
    nut=s3d.at(s3d.group('terminal',nut),ry=90,rz=-angle,z=diameter/2)
    s3d.material(nut,'brushed_steel',color='#a2a4a6')
    return s3d.group('faceted_connector',nut)

def round_mouth(diameter=32,length=26,bore=24,angle=63):
    mouth=s3d.tube('open_lip',d=diameter,d_in=bore,h=length)
    mouth=s3d.at(mouth,z=-length/2)
    mouth=s3d.at(s3d.group('mouth_axis',mouth),ry=90,rz=-angle,z=diameter/2)
    s3d.material(mouth,'steel',color='#96999b')
    return s3d.group('round_mouth',mouth)
