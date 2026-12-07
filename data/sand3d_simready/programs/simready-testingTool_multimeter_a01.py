import sand3d as s3d


def multimeter():
    m=s3d.at(meter(),x=-3,y=3,z=0.2)
    p=s3d.at(probe(),x=-43,y=78)
    q=s3d.at(second_probe(),x=-43,y=94)
    return s3d.assembly('multimeter',m,p,q)


def meter(w=158,d=78,h=31,base=9,bevel=7,waist=68,panel_w=30,panel_d=59,selector_d=40,grip_w=8,grip_h=6,socket_d=7,socket_pitch=17):
    half=w/2
    third=w/3
    step=w/12
    yd=d/2
    neck=waist/2
    edge=d/3
    r=bevel/2
    p=s3d.poly([(-half,-edge),(-half+step,-yd),(-third,-yd),(-step,-neck),(third,-neck),(half-step,-yd+r),(half,-edge),(half,edge),(half-step,yd-r),(third,neck),(-step,neck),(-third,yd),(-half+step,yd),(-half,edge)],fillet=bevel*2)
    body=s3d.extrude('housing',p,h=h)
    body=s3d.chamfer(body,d=bevel,edges='top bottom')
    body=s3d.at(body,z=base)
    body=s3d.pocket(body,s3d.rect(w=panel_w,d=panel_d,r=r),depth=grip_h/2,on=body.face('top').move(x=-third))
    body=s3d.hole(body,d=socket_d,depth=grip_h,on=body.face('top').move(x=third,y=-socket_pitch))
    body=s3d.hole(body,d=socket_d,depth=grip_h,on=body.face('top').move(x=third-socket_d/2))
    body=s3d.hole(body,d=socket_d,depth=grip_h,on=body.face('top').move(x=third,y=socket_pitch))
    s3d.material(body,'rubber',color='#30343a')
    foot=s3d.at(s3d.box('back_support',w=third,d=d*2/3,h=base+bevel),x=-w/4)
    foot=s3d.fillet(foot,r=r)
    s3d.material(foot,'plastic',color='#30343a')
    top=h+base-grip_h/6
    dial=s3d.at(s3d.cylinder('selector',d=selector_d,h=grip_h/3),x=-step,z=top)
    grip=s3d.at(s3d.box('selector_grip',w=grip_w,d=selector_d,h=grip_h),x=-step,z=top)
    grip=s3d.fillet(grip,r=grip_w/4)
    s3d.material(dial,'plastic',color='#45494c')
    s3d.material(grip,'plastic',color='#45494c')
    screen=s3d.at(s3d.extrude('lcd',s3d.rect(w=panel_w-r,d=panel_d-r,r=r),h=grip_h/6),x=-third,z=h+base-grip_h/2)
    s3d.material(screen,'glass',color='#809182')
    return s3d.group('meter_group',body,foot,dial,grip,screen)


def probe(length=114,radius=4,collar=6,tip=14):
    handle=probe_handle(length=length,radius=radius,collar=collar,tip=tip,color='#b52225')
    needle=probe_tip(length=length,radius=radius,collar=collar,tip=tip)
    lead=s3d.at(cable(),x=8,y=49,z=1)
    return s3d.group('probe_group',handle,needle,lead)

def probe_handle(length,radius,collar,tip,color):
    p=s3d.poly([(0,tip),(radius/2,tip),(radius,tip*1.2),(radius,tip*2),(collar,tip*2),(collar,tip*2+radius/2),(radius,tip*2+radius/2),(radius,length-tip*1.5),(radius*0.8,length-tip*1.5),(radius*0.65,length),(0,length)])
    ob=s3d.at(s3d.revolve('insulated_handle',p),ry=90,x=-length/2,z=collar)
    s3d.material(ob,'rubber',color=color)
    return ob

def probe_tip(length,radius,collar,tip):
    ob=s3d.at(s3d.cone('metal_tip',d=radius,h=tip,d2=0),ry=-90,x=-length/2+tip,z=collar)
    s3d.material(ob,'steel',color='#a8adb2')
    return ob


def cable(wire_d=2,h=18,tail=(49,-49),bend=(80,-32),shoulder=(70,0),crossing=(0,15),left_top=(-59,41),left_side=(-83,9),left_low=(-54,-17),right_top=(34,38),right_side=(52,12),right_low=(30,-2),end=(108,40),inset=7):
    a,b,c,e,f,g,j,k,l,m,n=tail,bend,shoulder,crossing,left_top,left_side,left_low,right_top,right_side,right_low,end
    low=h/3
    middle=h/2
    upper=h*2/3
    crest=h*3/4
    pts=[(*a,h/4),(*b,h/4),(*c,low),(*k,middle),(*e,middle),(*j,low),(*g,low),(*f,low),(*e,middle),(*m,middle),(*l,middle),(*k,middle),(e[0],e[1]+inset,crest),(j[0]+inset,j[1]+inset,middle),(g[0]+inset,g[1],middle),(f[0],f[1]-inset,middle),(e[0],e[1]-inset,middle),(m[0],m[1]-inset,middle),(l[0]+inset,l[1],middle),(k[0],k[1]+inset/2,middle)]
    pts += [(e[0],e[1],h),(j[0]+inset,j[1]+inset,upper),(g[0]+inset*2,g[1],upper),(f[0],f[1]-inset*2,upper),(e[0],e[1],upper),(m[0],m[1],upper),(l[0]+inset/2,l[1],upper),(l[0]+inset,l[1]+inset,low),(*n,low)]
    solid=s3d.wire('lead',s3d.spline(pts),d=wire_d)
    s3d.material(solid,'rubber',color='#b52225')
    connector=s3d.at(plug(),x=end[0],y=end[1],z=wire_d)
    return s3d.group('cable_group',solid,connector)


def plug(w=25,d=7,h=10,pin_d=3):
    block=s3d.at(s3d.box('plug_block',w=w/2,d=d,h=h),x=w/4)
    block=s3d.fillet(block,r=pin_d/4)
    neck=s3d.at(s3d.cone('strain_relief',d=pin_d,h=w/2,d2=d),ry=90,x=-w/2,z=h/2)
    s3d.material(block,'rubber',color='#b52225')
    s3d.material(neck,'rubber',color='#b52225')
    pin=s3d.at(s3d.cylinder('connector_pin',d=pin_d,h=d),rx=-90,x=w/4,y=d/4,z=h/2)
    s3d.material(pin,'steel',color='#a8adb2')
    return s3d.group('plug_group',block,neck,pin)


def second_probe(length=114,radius=4,collar=6,tip=14):
    handle=probe_handle(length=length,radius=radius,collar=collar,tip=tip,color='#25272b')
    needle=probe_tip(length=length,radius=radius,collar=collar,tip=tip)
    lead=s3d.at(second_cable(),x=11,y=39,z=1)
    return s3d.group('second_probe_group',handle,needle,lead)


def second_cable(wire_d=2,h=18,tail=(46,-39),bend=(75,-20),shoulder=(65,5),crossing=(-5,4),left_top=(-61,34),left_side=(-86,0),left_low=(-54,-24),right_top=(28,32),right_side=(42,8),right_low=(20,-12),end=(105,14),inset=6):
    a,b,c,e,f,g,j,k,l,m,n=tail,bend,shoulder,crossing,left_top,left_side,left_low,right_top,right_side,right_low,end
    low=h/3
    middle=h/2
    crest=h*3/4
    pts=[(*a,h/4),(*b,h/4),(*c,low),(*k,middle),(*e,middle),(*j,low),(*g,low),(*f,low),(*e,middle),(*m,middle),(*l,middle),(*k,middle),(e[0],e[1]+inset,crest),(j[0]+inset,j[1]+inset,middle),(g[0]+inset,g[1],middle),(f[0],f[1]-inset,middle),(e[0],e[1]-inset,middle),(m[0],m[1]-inset,middle),(l[0]+inset,l[1],middle),(l[0]+inset,l[1]+inset,low),(*n,low)]
    solid=s3d.wire('lead',s3d.spline(pts),d=wire_d)
    s3d.material(solid,'rubber',color='#25272b')
    connector=s3d.at(second_plug(),x=end[0],y=end[1],z=wire_d)
    return s3d.group('second_cable_group',solid,connector)


def second_plug(w=25,d=7,h=10,pin_d=3):
    block=s3d.at(s3d.box('plug_block',w=w/2,d=d,h=h),x=w/4)
    block=s3d.fillet(block,r=pin_d/4)
    neck=s3d.at(s3d.cone('strain_relief',d=pin_d,h=w/2,d2=d),ry=90,x=-w/2,z=h/2)
    s3d.material(block,'rubber',color='#25272b')
    s3d.material(neck,'rubber',color='#25272b')
    pin=s3d.at(s3d.cylinder('connector_pin',d=pin_d,h=d),rx=-90,x=w/4,y=d/4,z=h/2)
    s3d.material(pin,'steel',color='#a8adb2')
    return s3d.group('second_plug_group',block,neck,pin)
