import sand3d as s3d


def jack_stand():
    base = tapered_base()
    housing = s3d.at(upper_housing(), z=288)
    return s3d.assembly('jack_stand', base, housing)


def tapered_base(w=290,d=294,h=260,tw=64,td=112,t=5,lip=12,lh=4,aw=168,ah=80,ww=122,wh=118,wz=94,n=32,foot_open=210):
    outer=s3d.loft('casting',s3d.station(z=lh,w=w,d=d,n=n),s3d.station(z=h,w=tw,d=td,n=n))
    inner=s3d.loft('inside',s3d.station(z=lh,w=w-2*t,d=d-2*t,n=n),s3d.station(z=h+lh,w=tw-2*t,d=td-2*t,n=n))
    s3d.cut(outer,inner)
    arch=s3d.extrude('arch',s3d.poly([(-aw/2,-lh),(-aw/2,lh),(-aw/3,ah*0.7),(0,ah),(aw/3,ah*0.7),(aw/2,lh),(aw/2,-lh)],fillet=t),h=d+2*lip,both=True)
    arch=s3d.at(arch,rx=90)
    s3d.cut(outer,arch)
    window=s3d.extrude('window',s3d.poly([(-ww/2,0),(-ww/2,wh/4),(-ww/4,wh),(ww/4,wh),(ww/2,wh/4),(ww/2,0)],fillet=t*2),h=w,both=True)
    window=s3d.at(window,rx=90,rz=90,z=wz)
    s3d.cut(outer,window)
    sidearch=s3d.extrude('side_arch',s3d.rect(w=aw,d=ah,r=t*2),h=w,both=True)
    sidearch=s3d.at(sidearch,rx=90,rz=90)
    s3d.cut(outer,sidearch)
    lipob=s3d.extrude('foot_lip',s3d.rect(w=w+2*lip,d=d+2*lip,r=lip/2),h=lh+t/4)
    void=s3d.extrude('lip_void',s3d.rect(w=foot_open,d=foot_open,r=lip),h=lh*3)
    s3d.cut(lipob,void)
    s3d.join(outer,lipob)
    s3d.material(outer,'painted_metal',color='#b82420')
    return s3d.group('tapered_base',outer)


def upper_housing(w=54,d=104,h=134,t=4,sx=-40,sy=15,sd=32,sh=24):
    solid=s3d.extrude('sleeve',s3d.rect(w=w,d=d,r=t*2),h=h)
    solid=s3d.at(solid,y=-5,z=-28)
    bore=s3d.at(s3d.extrude('sleeve_inside',s3d.rect(w=w-2*t,d=d-2*t,r=t),h=h+2*t),y=-5,z=-28-t)
    s3d.cut(solid,bore)
    socket=s3d.at(s3d.tube('socket',d=sd,d_in=sd-2*t,h=sh),x=sx,y=sy,z=68)
    axle=s3d.at(s3d.cylinder('cross_pin',d=sh*0.7,h=w+sd*1.5),x=-(w+sd*1.5)/2,y=sy,z=82,ry=90)
    s3d.join(solid,axle)
    s3d.material(solid,'painted_metal',color='#b82420')
    s3d.material(socket,'painted_metal',color='#b82420')
    stem=s3d.at(lifting_stem(),y=-17,z=-193)
    plate=s3d.at(pivot_plate(),x=27,y=5,z=-4)
    twin=s3d.transform(s3d.copy(plate),mirror='x')
    handle=s3d.at(bent_handle(),x=5,y=-22,z=-8)
    return s3d.group('upper_housing',solid,socket,stem,plate,twin,handle)


def lifting_stem(w=34,d=60,h=371,t=7,shoulder=50):
    solid=s3d.extrude('rack_stem',s3d.poly([(-w/2,-d/2),(w/2,-d/2),(w/2,-d/2+t),(t/2,-d/2+t),(t/2,d/2-t),(w/2,d/2-t),(w/2,d/2),(-w/2,d/2),(-w/2,d/2-t),(-t/2,d/2-t),(-t/2,-d/2+t),(-w/2,-d/2+t)]),h=h)
    support=s3d.at(s3d.box('shoulder',w=shoulder,d=d+t*2,h=t),z=h-t)
    s3d.join(solid,support)
    s3d.material(solid,'steel',color='#55585a')
    top=s3d.at(saddle(),y=2,z=371)
    return s3d.group('lifting_stem',solid,top)


def saddle(w=44,d=158,h=88,t=12,ridge=6,pitch=22):
    profile=s3d.poly([(-d/2,h/2),(-d/3,h/2),(-d/5,0),(d/5,0),(d/3,h/2),(d/2,h/2),(d/2,h),(d/2-t,h),(d/3,h*0.74),(d/6,h*0.62),(-d/6,h*0.62),(-d/3,h*0.74),(-d/2+t,h),(-d/2,h)],fillet=t/4)
    solid=s3d.extrude('saddle_casting',profile,h=w,both=True)
    solid=s3d.at(solid,rx=90,rz=90)
    for y,z in [(-pitch*2,h*0.8),(-pitch,h*0.69),(0,h*0.68),(pitch,h*0.69),(pitch*2,h*0.8)]:
        rib=s3d.at(s3d.box('inner_ridge',w=w,d=ridge,h=ridge),y=y,z=z-ridge)
        s3d.join(solid,rib)
    s3d.material(solid,'steel',color='#55585a')
    return s3d.group('saddle',solid)


def pivot_plate(w=4,d=150,h=110,boss=38,bh=16):
    outline=s3d.poly([(-d*0.4,0),(d*0.55,0),(d*0.55,h/3),(d/8,h),(-d*0.4,h)],fillet=w)
    solid=s3d.extrude('plate',outline,h=w,both=True)
    solid=s3d.at(solid,rx=90,rz=90)
    pivot=s3d.at(s3d.cylinder('pivot_boss',d=boss,h=bh),ry=90,y=d/3,z=h/3)
    pin=s3d.at(s3d.cylinder('pin',d=boss/2,h=bh+w),ry=90,y=d/3,z=h/3)
    s3d.join(solid,pivot,pin)
    s3d.material(solid,'painted_metal',color='#b82420')
    return s3d.group('pivot_plate',solid)


def bent_handle(w=94,d=152,h=24,rod=20):
    solid=s3d.wire('bent_lever',path=[(w/2,-d/2,h/2),(-w/3,-d/2,h/2),(-w/2,-d/3,h/2),(-w/2,d/2,h/2),(w/4,d/2,h/2)],d=rod,fillet=rod)
    s3d.material(solid,'steel',color='#55585a')
    return s3d.group('bent_handle',solid)
