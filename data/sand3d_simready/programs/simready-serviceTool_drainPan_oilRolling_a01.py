import sand3d as s3d

def platform_cart():
    p = s3d.at(platform(), x=37, y=40, z=24)
    f = s3d.at(caster_fork(), x=-211.5, y=566.5, z=25)
    g = s3d.transform(s3d.at(caster_fork(wheel_joint="joint_frontRightWheel_01_joint_00"),x=-211.5,y=566.5,z=25), mirror="x", x=73.3)
    h = s3d.at(t_handle(), x=36.5, y=480, z=252)
    w = s3d.at(large_wheel(), x=-285.5, y=-578, z=-2)
    v = s3d.transform(s3d.copy(w), mirror="x", x=73.3)
    c = s3d.at(crank_handle(), x=164.5, y=683, z=79)
    s3d.joint("joint_frontLeftMetalhingde_01_joint_00", f, s3d.local(p, x=-249, y=502, z=81), kind="continuous", axis="+Z")
    s3d.joint("joint_frontRightMetalhingde_01_joint_00", g, s3d.local(p, x=248, y=502, z=83), kind="continuous", axis="+Z")
    s3d.joint("joint_handle_01_joint_00", h, s3d.local(p, x=0, y=431, z=242), axis="-X", range=(0,90))
    s3d.joint("joint_backRightWheel_01_joint_00", w, s3d.local(p, x=-322, y=-618, z=53), kind="continuous", axis="-X")
    s3d.joint("joint_backLeftWheel_01_joint_00", v, s3d.local(p, x=321, y=-618, z=53), kind="continuous", axis="-X")
    s3d.joint("joint_swivelHandle_01_joint_00", c, s3d.local(p, x=121, y=621, z=156), kind="continuous", axis="+Y")
    return s3d.assembly("platform_cart", p,f,g,h,w,v,c)

def platform(w=605, d=1006, h=260, t=5, rise=46, border=36, deck=249, mount_w=68, mount_d=130, mech_w=114):
    outline = s3d.poly([(-d/2,rise),(d/2,0),(d/2,h),(-d/2,h)])
    outer = s3d.at(s3d.extrude("shell", outline, h=w), x=-w/2, y=-91, rx=90, rz=90)
    inner = s3d.poly([(-d/2+t,rise+t),(d/2-t,t),(d/2-t,h+t),(-d/2+t,h+t)])
    tool = s3d.at(s3d.extrude("inside", inner, h=w-2*t), x=-w/2+t, y=-91, rx=90, rz=90)
    outer = s3d.cut(outer,tool)
    rim = s3d.at(s3d.box("border", w,d,t), y=-91,z=h-t)
    rim = s3d.pocket(rim,s3d.rect(w-2*border,d-2*border),depth=t*2,on=rim.face("top"))
    top = s3d.at(s3d.box("deck", w-2*border,d-2*border,t),y=-91,z=deck)
    plates = s3d.at(s3d.box("caster_mount",mount_w,mount_d,t), x=-248.5,y=460,z=90)
    other = s3d.transform(s3d.copy(plates),mirror="x")
    axle = s3d.at(s3d.cylinder("axle",26,w+70),x=-w/2-35,y=-618,z=53,ry=90)
    mechanism = s3d.at(s3d.box("mechanism",mech_w,52,132),x=121,y=585,z=84)
    shelf = s3d.at(s3d.box("mechanism_shelf",mech_w,180,t*2),x=121,y=520,z=198)
    s3d.material([outer,rim,top,plates,other,axle,mechanism,shelf],"painted_metal",color="#536669")
    return s3d.group("platform",outer,rim,top,plates,other,axle,mechanism,shelf)

def caster_fork(w=49,d=97,h=98,t=5,bearing=40,wheel_joint="joint_frontLeftWheel_01_joint_00"):
    cap = s3d.at(s3d.cylinder("swivel",bearing,t*3),y=-24.5,z=h-t*3)
    stem = s3d.at(s3d.cylinder("stem",15,35),y=-24.5,z=h-35)
    profile = s3d.poly([(-d/2,h-t*2),(-d/2+12,h), (d/2,h/2), (d/2-15,0),(d/2-40,0),(-d/2+10,h/2)])
    cheek = s3d.at(s3d.extrude("fork_cheek",profile,h=t),x=-w/2,rx=90,rz=90)
    twin = s3d.transform(s3d.copy(cheek),x=w-t)
    solid = s3d.join(cap,stem,cheek,twin)
    s3d.material(solid,"steel",color="#9b9e9b")
    wheel = s3d.at(caster_wheel(),y=11,z=-25)
    parent = s3d.group("caster_fork",solid,wheel)
    s3d.joint(wheel_joint,wheel,s3d.local(parent,x=0,y=11.5,z=9),kind="continuous",axis="-X")
    return parent

def caster_wheel(w=23,d=67):
    disc = s3d.at(s3d.cylinder("tire",d,w),x=-w/2,z=d/2,ry=90)
    hub = s3d.at(s3d.cylinder("hub",d/2,w+2),x=-w/2-1,z=d/2,ry=90)
    s3d.material(disc,"rubber",color="#323637")
    s3d.material(hub,"steel",color="#a6a9a8")
    return s3d.group("caster_wheel",disc,hub)

def t_handle(w=191,h=522,post=19,grip=24,latch=42):
    shaft=s3d.at(s3d.box("post",post,post,h-grip/2),y=-9,z=0)
    bar=s3d.at(s3d.cylinder("grip",grip,w),x=-w/2,y=-9,z=h-grip/2,ry=90)
    hook=s3d.at(s3d.box("latch",6,post,latch),y=12,z=h-114)
    link=s3d.at(s3d.box("link",6,32,6),y=5,z=h-114)
    s3d.material([shaft,bar,hook,link],"steel",color="#777e7c")
    return s3d.group("t_handle",shaft,bar,hook,link)

def large_wheel(w=41,d=156,rim=7,hub=50):
    tire=s3d.at(s3d.tube("tire",d,d-2*rim,w-4),x=-w/2+2,z=d/2,ry=90)
    face=s3d.at(s3d.cylinder("wheel_face",d-2*rim,w-12),x=-w/2+6,z=d/2,ry=90)
    boss=s3d.at(s3d.cylinder("hub",hub,w+2),x=-w/2-1,z=d/2,ry=90)
    s3d.material(tire,"rubber",color="#363a3a")
    s3d.material([face,boss],"steel",color="#919794")
    return s3d.group("large_wheel",tire,face,boss)

def crank_handle(h=108,w=35,d=48,rod=6):
    arm=s3d.wire("crank",[(-6.5,-22,h-7),(-6.5,-12,h-15),(0,-12,12),(0,d/2-5,5),(w/2,d/2-5,5)],d=rod)
    s3d.material(arm,"steel",color="#9c9f98")
    return s3d.group("crank_handle",arm)
