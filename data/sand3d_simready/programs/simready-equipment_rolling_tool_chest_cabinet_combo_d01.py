import sand3d as s3d


def tool_chest():
    root=s3d.at(cabinet(),x=-9,y=-7,z=83)
    cf=s3d.at(caster_front(wheel_name='03'),x=288.5,y=139.5,z=24)
    cf2=s3d.at(caster_front(wheel_name='01'),x=-305.5,y=142,z=24)
    cb=s3d.at(caster_back(wheel_name='04'),x=288.5,y=-155,z=24)
    cb2=s3d.at(caster_back(wheel_name='02'),x=-305.5,y=-157.5,z=24)
    s3d.joint('joint_supportWheel_03_joint_00',cf,s3d.local(root,x=297,y=148,z=0),kind='continuous',axis='+Z')
    s3d.joint('joint_supportWheel_01_joint_00',cf2,s3d.local(root,x=-297,y=147,z=0),kind='continuous',axis='+Z')
    s3d.joint('joint_supportWheel_04_joint_00',cb,s3d.local(root,x=297,y=-150,z=0),kind='continuous',axis='+Z')
    s3d.joint('joint_supportWheel_02_joint_00',cb2,s3d.local(root,x=-297,y=-149,z=0),kind='continuous',axis='+Z')
    a=s3d.at(small_drawer_outer(),x=176.5,y=-29,z=966)
    a2=s3d.transform(s3d.copy(a),mirror='x',x=-18)
    b=s3d.at(small_drawer_center(),x=-8.5,y=-28.5,z=966)
    c=s3d.at(upper_drawer(),x=-9,y=-28.5,z=904)
    e=s3d.at(middle_drawer(),x=-9,y=-28.5,z=841)
    f=s3d.at(deep_upper_drawer(),x=-9,y=-29,z=750)
    g=s3d.at(lower_drawer_top(),x=-9,y=17.5,z=608)
    k=s3d.at(lower_drawer_bottom(),x=-9,y=17.5,z=516)
    s3d.joint('joint_drawer_01_joint_00',a,s3d.local(root,x=185,y=32,z=907),kind='prismatic',axis='+Y',range=(0,211.9))
    s3d.joint('joint_drawer_03_joint_00',a2,s3d.local(root,x=-184,y=32,z=907),kind='prismatic',axis='+Y',range=(0,211.9))
    s3d.joint('joint_drawer_02_joint_00',b,s3d.local(root,x=0,y=32,z=907),kind='prismatic',axis='+Y',range=(0,211.9))
    s3d.joint('joint_drawer_04_joint_00',c,s3d.local(root,x=0,y=32,z=846),kind='prismatic',axis='+Y',range=(0,211.9))
    s3d.joint('joint_drawer_05_joint_00',e,s3d.local(root,x=0,y=32,z=784),kind='prismatic',axis='+Y',range=(0,211.9))
    s3d.joint('joint_drawer_06_joint_00',f,s3d.local(root,x=1,y=7,z=674),kind='prismatic',axis='+Y',range=(0,223.2))
    s3d.joint('joint_drawer_07_joint_00',g,s3d.local(root,x=0,y=68,z=552),kind='prismatic',axis='+Y',range=(0,249.1))
    s3d.joint('joint_drawer_08_joint_00',k,s3d.local(root,x=0,y=68,z=459),kind='prismatic',axis='+Y',range=(0,249.1))
    cover=s3d.at(lid(),x=-9,y=-38.5,z=1063)
    s3d.joint('joint_cover_01_joint_00',cover,s3d.local(root,x=-14,y=-160,z=982),axis='-X',range=(-90,0))
    handle=s3d.at(lifting_handle(),x=296.5,y=-38,z=958)
    twin=s3d.transform(s3d.copy(handle),mirror='x',x=-18)
    s3d.joint('joint_handle_02_joint_00',handle,s3d.local(root,x=303,y=-2,z=903),axis='+Y',range=(-130,0))
    s3d.joint('joint_handle_01_joint_00',twin,s3d.local(root,x=-303,y=-1,z=903),axis='+Y',range=(0,138))
    latch=s3d.at(lid_lock(),x=-6,y=95,z=1021)
    s3d.joint('joint_lock_01_joint_00',latch,s3d.local(root,x=0,y=101,z=968),axis='+Y',range=(-90,0))
    return s3d.assembly('tool_chest',root,cf,cf2,cb,cb2,a,a2,b,c,e,f,g,k,cover,handle,twin,latch)


def cabinet(w=620,d=330,h=670,t=12,upper_w=600,upper_d=260,upper_h=316,upper_y=-31,bar_x=365,bar_z=655,bar_d=28,border=22,deck_z=641,panel_h=398,panel_z=35,upper_shelf=951):
    lower=s3d.box('lower carcass',w=w,d=d,h=h)
    lower=s3d.shell(lower,t=t,open='+Y +Z')
    panel=s3d.at(s3d.box('lower front',w=w-2*border+t/4,d=8,h=panel_h),y=d/2-16,z=panel_z)
    shelf=s3d.at(s3d.box('lower shelf',w=w-t,d=d-t,h=t/4),z=panel_z+panel_h-t/4)
    deck=s3d.at(s3d.box('work tray',w=w-t,d=d-t,h=t/4),z=deck_z)
    post=s3d.at(s3d.box('front border',w=border,d=border,h=h),x=(w-border)/2,y=(d-border)/2)
    twin=s3d.transform(s3d.copy(post),mirror='x')
    sill=s3d.at(s3d.box('bottom border',w=w,d=border,h=panel_z),y=(d-border)/2)
    rail=s3d.at(s3d.box('ledge rail',w=w,d=border,h=t*3/4),y=(d-border)/2,z=deck_z)
    lower=s3d.join(lower,panel,shelf,deck,post,twin,sill,rail)
    upper=s3d.box('upper carcass',w=upper_w,d=upper_d,h=upper_h)
    upper=s3d.shell(upper,t=t,open='+Y +Z')
    upper=s3d.at(upper,y=upper_y,z=h-t/4)
    rim=s3d.at(s3d.box('top front rail',w=upper_w,d=t/2,h=34),y=upper_y+upper_d/2-t/4,z=h+upper_h-38)
    jamb=s3d.at(s3d.box('upper front border',w=border,d=t/2,h=upper_h),x=(upper_w-border)/2,y=upper_y+upper_d/2-t/4,z=h-t/4)
    jamb2=s3d.transform(s3d.copy(jamb),mirror='x')
    shelf2=s3d.at(s3d.box('upper shelf',w=upper_w-t,d=upper_d-t,h=t/4),y=upper_y,z=upper_shelf)
    upper=s3d.join(upper,rim,shelf2,jamb,jamb2)
    bar=s3d.at(s3d.cylinder('push bar',d=bar_d,h=d-5),x=bar_x,y=(d-5)/2,z=bar_z,rx=90)
    other=s3d.transform(s3d.copy(bar),mirror='x')
    peg=s3d.wire('bar mount',path=[(w/2-t/4,-94,bar_z-45),(bar_x,-94,bar_z)],d=12)
    peg2=s3d.transform(s3d.copy(peg),y=188)
    pegs=s3d.group('mounts',peg,peg2)
    mirror=s3d.transform(s3d.copy(pegs),mirror='x')
    s3d.material(lower,'painted_metal',color='#30363d')
    s3d.material(upper,'painted_metal',color='#30363d')
    for ob in [bar,other,pegs,mirror]:
        s3d.material(ob,'chrome')
    return s3d.group('cabinet',lower,upper,bar,other,pegs,mirror)


def caster_front(w=65,d=49,h=58,t=4,wheel_name='03'):
    solid=fork_shape(w=w,d=d,h=h,t=t)
    wheel=s3d.at(wheel_front(),x=20,y=1.5,z=-23)
    parent=s3d.group('caster_front',solid)
    s3d.joint('joint_wheel_'+wheel_name+'_joint_00',wheel,s3d.local(parent,x=19.5,y=23.5,z=13),kind='continuous',axis='+Y')
    return s3d.group('caster_front_group',parent,wheel)

def fork_shape(w,d,h,t):
    cheek=s3d.extrude('fork cheek',s3d.poly([(-w/2,13),(-w/2,36),(-8,40),(7,36),(w/2,15),(28,3),(18,0),(1,12)],fillet=3),h=t)
    cheek=s3d.at(cheek,y=d/2,rx=90)
    twin=s3d.transform(s3d.copy(cheek),y=-d+t)
    boss=s3d.at(s3d.cylinder('swivel',d=22,h=22),z=h-22)
    bridge=s3d.at(s3d.box('fork bridge',w=22,d=d,h=t),z=36)
    solid=s3d.join(cheek,twin,boss,bridge)
    s3d.material(solid,'steel')
    return solid


def wheel_front(w=75,d=34,h=74,rim=12,hub=20,spoke=8):
    tire,core=wheel_solids(d=d,h=h,rim=rim,hub=hub,spoke=spoke)
    return s3d.group('wheel_front',tire,core)

def wheel_solids(d,h,rim,hub,spoke):
    tire=s3d.tube('tire',d=h,d_in=h-2*rim,h=d)
    tire=s3d.fillet(tire,r=3,edges='top bottom')
    core=s3d.cylinder('hub',d=hub,h=d)
    arm=s3d.at(s3d.box('spoke',w=(h-hub)/2+2,d=spoke,h=spoke),x=(h+hub)/4,z=(d-spoke)/2)
    arms=s3d.at(arm,on=s3d.ring(n=3,r=0))
    core=s3d.join(core,arms)
    s3d.material(tire,'rubber',color='#25272a')
    s3d.material(core,'steel')
    tire=s3d.at(tire,y=d/2,z=h/2,rx=90)
    core=s3d.at(core,y=d/2,z=h/2,rx=90)
    return tire,core


def caster_back(w=65,d=50,h=58,t=4,wheel_name='04'):
    solid=fork_shape(w=w,d=d,h=h,t=t)
    wheel=s3d.at(wheel_back(),x=19.5,y=-1.5,z=-23)
    parent=s3d.group('caster_back',solid)
    s3d.joint('joint_wheel_'+wheel_name+'_joint_00',wheel,s3d.local(parent,x=19.5,y=24,z=13),kind='continuous',axis='+Y')
    return s3d.group('caster_back_group',parent,wheel)


def wheel_back(w=72,d=33,h=73,rim=12,hub=20,spoke=8):
    tire,core=wheel_solids(d=d,h=h,rim=rim,hub=hub,spoke=spoke)
    return s3d.group('wheel_back',tire,core)


def small_drawer_outer(w=185,d=242,h=62,t=2):
    return s3d.group('small_drawer_outer',drawer_tray(w=w,d=d,h=h,t=t))

def drawer_tray(w,d,h,t):
    solid=s3d.box('drawer tray',w=w,d=d-8,h=h)
    solid=s3d.shell(solid,t=t,open='top')
    solid=s3d.at(solid,y=-4)
    lip=s3d.at(s3d.box('pull lip',w=w-t*2,d=10,h=t*2),y=d/2-5,z=12)
    solid=s3d.join(solid,lip)
    s3d.material(solid,'painted_metal',color='#b52c26')
    return solid


def small_drawer_center(w=185,d=241,h=62,t=2):
    return s3d.group('small_drawer_center',drawer_tray(w=w,d=d,h=h,t=t))


def upper_drawer(w=554,d=241,h=62,t=3):
    return s3d.group('upper_drawer',drawer_tray(w=w,d=d,h=h,t=t))


def middle_drawer(w=554,d=241,h=63,t=3):
    return s3d.group('middle_drawer',drawer_tray(w=w,d=d,h=h,t=t))


def deep_upper_drawer(w=554,d=242,h=91,t=3):
    return s3d.group('deep_upper_drawer',drawer_tray(w=w,d=d,h=h,t=t))


def lower_drawer_top(w=574,d=267,h=91,t=3):
    return s3d.group('lower_drawer_top',drawer_tray(w=w,d=d,h=h,t=t))


def lower_drawer_bottom(w=574,d=267,h=91,t=3):
    return s3d.group('lower_drawer_bottom',drawer_tray(w=w,d=d,h=h,t=t))


def lid(w=600,d=261,h=28,t=3):
    solid=s3d.box('lid',w=w,d=d,h=h)
    solid=s3d.shell(solid,t=t,open='bottom')
    s3d.material(solid,'painted_metal',color='#30363d')
    return s3d.group('lid',solid)


def lifting_handle(w=9,d=60,h=30,t=5):
    solid=s3d.wire('folding handle',path=[(0,-(d-t)/2,h-t/2),(0,-(d-t)/2,t/2),(0,(d-t)/2,t/2),(0,(d-t)/2,h-t/2)],d=t,closed=True,fillet=10)
    s3d.material(solid,'chrome')
    return s3d.group('lifting_handle',solid)


def lid_lock(w=18,d=20,h=59,t=3):
    solid=s3d.box('latch',w=w,d=t,h=h)
    s3d.material(solid,'chrome')
    return s3d.group('lid_lock',solid)
