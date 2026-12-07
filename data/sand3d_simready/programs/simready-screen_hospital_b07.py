import sand3d as s3d

def curtain_enclosure():
    rail=s3d.at(overhead_rail(),x=455,y=-1024,z=2974)
    straight=s3d.at(straight_curtain(),x=1969,y=147,z=45)
    gathered=s3d.at(gathered_curtain(),x=-1134,y=40,z=45)
    return s3d.assembly('curtain_enclosure',rail,straight,gathered)

def overhead_rail(w=3094,d=3190,h=526,rod=36,corner=180,angle=1.75,suspension=14):
    rail=s3d.wire('rail',path=[(-w/2,d/2,rod/2),(-w/2,-d/2,rod/2),(w/2,-d/2,rod/2),(w/2,d/2,rod/2)],d=rod,fillet=corner)
    rail=s3d.at(rail,rz=angle)
    wires=[]
    for x in (-w/2+corner/2,w/2-corner/2):
        wire=s3d.at(s3d.cylinder('suspension',d=suspension,h=h-rod),x=x,y=-d/2+corner/2,z=rod/2)
        wires.append(s3d.transform(wire,rz=angle))
    s3d.material(rail,'chrome',color='#93999c')
    for ob in wires:
        s3d.material(ob,'steel',color='#93999c')
    return s3d.group('overhead_rail',rail,*wires)

def straight_curtain(w=190,d=690,h=2910,folds=8,wall=15,drift=15,loop_d=52):
    pieces=[]
    for i in range(folds):
        y=(i-(folds-1)/2)*d/folds
        x=((-1)**i)*w/10
        pleat=s3d.loft('fold',s3d.station(z=0,w=w,d=d/folds*1.15,x=x,y=y),s3d.station(z=h/2,w=w*0.95,d=d/folds*1.1,x=x+drift,y=y+drift/2),s3d.station(z=h,w=w*0.85,d=d/folds,x=x+drift,y=y+drift))
        s3d.material(pleat,'fabric',color='#b6b0a3')
        pieces.append(pleat)
        loop=s3d.at(s3d.torus('hanging_loop',d=loop_d,d_wire=wall/2),x=drift,y=y,z=h,rx=90)
        s3d.material(loop,'steel',color='#93999c')
        pieces.append(loop)
    return s3d.group('straight_curtain',*pieces)

def gathered_curtain(w=190,d=850,h=2910,folds=8,wall=15,waist=1450,bottom_d=520,waist_d=440,shift=125,loop_d=52):
    pieces=[]
    for i in range(folds):
        f=(i-(folds-1)/2)/folds
        x=((-1)**i)*w/10
        pleat=s3d.loft('fold',s3d.station(z=0,w=w,d=bottom_d/folds*1.15,x=x-10,y=f*bottom_d+shift),s3d.station(z=waist,w=w*0.8,d=waist_d/folds*1.15,x=x,y=f*waist_d+shift),s3d.station(z=h,w=w*0.85,d=d/folds*1.1,x=x+10,y=f*d))
        s3d.material(pleat,'fabric',color='#b6b0a3')
        pieces.append(pleat)
        loop=s3d.at(s3d.torus('hanging_loop',d=loop_d,d_wire=wall/2),x=10,y=f*d,z=h,rx=90)
        s3d.material(loop,'steel',color='#93999c')
        pieces.append(loop)
    band=s3d.extrude('tie_band',profile=s3d.ellipse(w=w*1.1,d=waist_d+wall),h=wall*2)
    tool=s3d.extrude('belt_inside',profile=s3d.ellipse(w=w*1.1-wall*2,d=waist_d-wall),h=wall*4)
    band=s3d.cut(band,s3d.at(tool,z=-wall))
    band=s3d.at(band,y=shift,z=waist)
    s3d.material(band,'fabric',color='#9b9589')
    return s3d.group('gathered_curtain',*pieces,band)
