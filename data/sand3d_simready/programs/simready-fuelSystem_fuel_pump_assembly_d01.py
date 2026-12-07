import sand3d as s3d


def pump():
    body = s3d.at(casing(), y=-27, z=13)
    flange = s3d.at(drive_flange(), y=-1)
    cover = s3d.at(dome_cover(), x=50, y=-24, z=103)
    image = s3d.transform(s3d.copy(cover), mirror="x")
    cap = s3d.at(tower(), x=8, y=-21, z=113)
    necks = s3d.at(hose_necks(), x=8.5, y=-51, z=103.5)
    rear = s3d.at(rear_cover(), y=-57, z=24)
    return s3d.assembly("pump", body, flange, cover, image, cap, necks, rear)


def casing(w=74, d=66, h=100, ledge_w=72, ledge_d=63, ledge_t=5, rib=6):
    upper_w=w-8
    upper_d=d-14
    square=10
    body = s3d.loft("cast_body", s3d.station(z=12,w=25,d=47,y=-5,n=4), s3d.station(z=27,w=64,d=d,n=6), s3d.station(z=44,w=w,d=d,y=-2,n=square), s3d.station(z=72,w=upper_w,d=upper_d,y=2,n=square),s3d.station(z=h-ledge_t,w=upper_w,d=upper_d,y=2,n=square))
    ledge = s3d.at(s3d.box("ledge",w=ledge_w,d=ledge_d,h=ledge_t),z=h-ledge_t)
    s3d.fillet(ledge,r=3,edges="side")
    lower=s3d.at(s3d.box("lower_rim",w=w,d=d,h=rib),z=22)
    s3d.fillet(lower,r=8,edges="side")
    pads=s3d.at(s3d.box("rear_shoulders",w=20,d=14,h=24),on=s3d.grid(nx=2,px=52),y=-28,z=71)
    s3d.join(body,ledge,lower,pads)
    rail=s3d.tube("cross_rail",d=14,d_in=rib,h=w+8)
    rail=s3d.at(rail,ry=90,x=-w/2-4,y=-28,z=62)
    seats=s3d.at(s3d.cylinder("ledge_seats",d=10,h=rib),on=s3d.grid(nx=2,ny=2,px=54,py=43),z=h-1)
    s3d.join(body,seats)
    s3d.material(body,"aluminium",color="#777b7a",roughness=0.65)
    s3d.material(rail,"aluminium",color="#777b7a",roughness=0.65)
    return s3d.group("casing",body,rail)


def drive_flange(w=117, d=10, h=108, disc=95, ear=18, pitch=51):
    plate = s3d.cylinder("flange",d=disc,h=d)
    ears = s3d.at(s3d.cylinder("ears",d=ear,h=d),on=s3d.grid(nx=2,px=2*pitch),y=3)
    foot=s3d.at(s3d.cylinder("foot",d=ear,h=d),y=-48)
    shoulder=s3d.at(s3d.extrude("shoulder",s3d.rect(w=66,d=28,r=3),h=d),y=42)
    s3d.join(plate,ears,foot,shoulder)
    s3d.hole(plate,d=8,on=s3d.grid(nx=2,px=2*pitch).move(y=3))
    s3d.hole(plate,d=8,on=(0,-48))
    plate = s3d.at(plate,rx=90,z=57,y=d/2)
    face=s3d.at(s3d.cylinder("raised_face",d=82,h=2),rx=-90,z=57,y=3)
    bolts = s3d.at(s3d.cylinder("bolts",d=17,h=3),on=s3d.ring(n=4,r=31,start=-80))
    heads = s3d.at(s3d.cylinder("heads",d=9,h=2),on=s3d.ring(n=4,r=31,start=-80),z=2)
    bolts = s3d.at(s3d.group("bolts",bolts,heads),rx=-90,z=57,y=3)
    shaft = s3d.at(drive_shaft(),y=4,z=35)
    s3d.material(plate,"aluminium",color="#777b7a")
    s3d.material(face,"aluminium",color="#777b7a")
    s3d.material(bolts,"steel",color="#777b7a")
    return s3d.group("drive_flange",plate,face,bolts,shaft)


def drive_shaft(w=42, d=81.1, h=44, collar=26, shaft_d=26, tip=19, tip_l=15):
    sleeve=s3d.tube("bearing",d=w,d_in=30,h=collar)
    lip=s3d.at(s3d.tube("bearing_lip",d=w+2,d_in=30,h=3),z=collar-3)
    s3d.join(sleeve,lip)
    solid=s3d.revolve("shaft",s3d.poly([(0,0),(shaft_d/2,0),(shaft_d/2,10),(tip/2,d-tip_l),(tip/2,d-2),(tip/2-2,d),(0,d)]))
    s3d.hole(solid,d=6,on=solid.face("+Z"),depth=5)
    solid=s3d.at(solid,rx=-90,z=h/2)
    sleeve=s3d.at(sleeve,rx=-90,z=h/2)
    s3d.material(solid,"steel",color="#858887",roughness=0.4)
    s3d.material(sleeve,"aluminium",color="#777b7a")
    return s3d.group("drive_shaft",solid,sleeve)


def dome_cover(d=56, length=44, boss=29, tip=17, tilt=45, stem_d=45, stem_l=50, rib=5):
    solid = s3d.revolve("cover",s3d.poly([(0,0),(d/2-4,0),(d/2,4),(d/2,12),s3d.arc(through=(d/2-3,20),to=(boss/2+3,25)),(boss/2,25),(boss/2,31),(boss/2-3,34),(tip/2,34),(tip/2,length-2),s3d.arc(through=(tip/2-1,length),to=(0,length)),(0,0)]))
    stem=s3d.at(s3d.cylinder("stem",d=stem_d,h=stem_l+1),z=-stem_l)
    rails=s3d.at(s3d.box("reinforcing_rail",w=8,d=rib,h=stem_l),on=s3d.grid(nx=1,ny=2,py=stem_d),z=-stem_l)
    ears=s3d.at(s3d.cylinder("cover_ear",d=11,h=rib),rx=90,y=d/2+rib/2,z=8)
    s3d.join(solid,stem,rails,ears)
    solid = s3d.at(solid,ry=tilt)
    s3d.material(solid,"aluminium",color="#777b7a",roughness=0.55)
    return s3d.group("dome_cover",solid)


def tower(d=26,h=39,base=36, collar=30):
    solid=s3d.revolve("tower",s3d.poly([(0,0),(base/2,0),(base/2,3),(d/2,3),(d/2,h-16),(collar/2,h-16),(collar/2,h-9),(d/2,h-9),(d/2,h-2),(d/2+1,h-2),(d/2+1,h),(0,h)]))
    tab=s3d.at(s3d.box("tab",w=12,d=22,h=8),x=-12,z=h-9)
    s3d.join(solid,tab)
    s3d.material(solid,"aluminium",color="#777b7a")
    return s3d.group("tower",solid)


def hose_necks(pitch=33,d=12,h=35,base=16):
    neck=s3d.cylinder("neck",d=d,h=h)
    collar=s3d.extrude("hex",s3d.polygon(n=6,d=base),h=8)
    s3d.join(neck,collar)
    for z in (14,19,24):
        ridge=s3d.at(s3d.cylinder("ridge",d=d+2,h=2),z=z)
        s3d.join(neck,ridge)
    s3d.hole(neck,d=d-3,on=neck.face("+Z"),depth=h-2)
    necks=s3d.at(neck,on=s3d.grid(nx=2,px=pitch))
    s3d.material(necks,"steel",color="#858887")
    return s3d.group("hose_necks",necks)


def rear_cover(w=48,d=7,h=44, boss=25, bolt=12, plug=20):
    plate=s3d.extrude("rear_plate",s3d.rect(w=w,d=h,r=3),h=d)
    access=s3d.at(s3d.cylinder("access",d=boss,h=3),z=d-1,y=-3)
    s3d.join(plate,access)
    plate=s3d.at(plate,rx=90,z=36,y=d/2)
    bolts=s3d.at(s3d.cylinder("rear_bolts",d=bolt,h=d),on=s3d.grid(nx=2,px=43))
    bolts=s3d.at(s3d.group("bolts",bolts),rx=90,z=26,y=d/2)
    drain=s3d.at(s3d.extrude("drain",s3d.polygon(n=6,d=plug),h=14),ry=135,x=21,y=30,z=14)
    twin=s3d.transform(s3d.copy(drain),mirror="x")
    s3d.material(plate,"aluminium",color="#777b7a")
    s3d.material(bolts,"steel",color="#777b7a")
    s3d.material(drain,"steel",color="#777b7a")
    s3d.material(twin,"steel",color="#777b7a")
    return s3d.group("rear_cover",plate,bolts,drain,twin)
