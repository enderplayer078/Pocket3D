import sand3d as s3d


def luggage_cart():
    root = s3d.at(platform_frame(), y=5.5, z=79)
    fork = s3d.at(caster_fork(), x=-224, y=503, z=79)
    other = s3d.transform(s3d.at(caster_fork(joint_name="joint_sm_tire2_a01_joint_00"), x=-224, y=503, z=79), mirror="x")
    s3d.joint("joint_sm_wheel1_a01_joint_00", fork, s3d.local(root, x=-229, y=467.5, z=157), axis="+Z", range=(-3.1, 3.1))
    s3d.joint("joint_sm_wheel2_a01_joint_00", other, s3d.local(root, x=229, y=467.5, z=157), axis="+Z", range=(-3.1, 3.1))
    wheels = s3d.at(fixed_wheel_pair(), y=-416)
    s3d.joint("joint_sm_tire3_a01_joint_00", wheels, s3d.local(root, y=-421.5, z=23), kind="continuous", axis="+X")
    return s3d.assembly("luggage_cart", root, fork, other, wheels)


def platform_frame(w=671.5, d=1103, plate_z=160, thick=52, corner=65, tube=32, post=264, front=502.5, back=-456.5, rail_low=265, rail_high=602, top=858, handle_y=-558.5, handle_x=203, wheel_x=229, fixed_y=-421.5, brace_inset=172, brace_h=36):
    base = s3d.extrude("rim", s3d.rect(w=w, d=d, r=corner), h=thick)
    s3d.fillet(base, r=10)
    s3d.shell(base,t=5,open="bottom")
    base=s3d.at(base,y=(front+back)/2,z=plate_z)
    rails=[]
    for y in (front, back):
        path=[(-post,y,plate_z+thick),(-post,y,rail_high-35),(-post+35,y,rail_high),(post-35,y,rail_high),(post,y,rail_high-35),(post,y,plate_z+thick)]
        rails.append(s3d.wire("end_frame", path, d=tube, fillet=35))
        rails.append(s3d.wire("bottom_rail", [(-post,y,rail_low),(post,y,rail_low)], d=tube))
        for x in (-post/3,post/3):
            rails.append(s3d.wire("inner_bar", [(x,y,rail_low),(x,y,rail_high)], d=tube))
    rails.append(s3d.wire("handle", [(-post,back,rail_high),(-handle_x,handle_y,top),(handle_x,handle_y,top),(post,back,rail_high)], d=tube, fillet=35))
    supports=[]
    for y in (back+brace_inset-tube,back+brace_inset,(front+back)/2,front-brace_inset,front-brace_inset+tube):
        supports.append(s3d.at(s3d.box("cross_brace",w=w-tube,d=tube,h=brace_h),y=y,z=plate_z+7))
    for x in (-wheel_x,wheel_x):
        supports.append(s3d.at(s3d.box("mount", w=102, d=115, h=16), x=x,y=fixed_y,z=plate_z-16))
        for side in (-1,1):
            supports.append(s3d.at(s3d.box("fixed_cheek", w=5,d=46,h=130), x=x+side*34,y=fixed_y,z=23))
    group=s3d.group("platform_frame",base,rails,supports)
    s3d.material(group,"brushed_steel",color="#92999c")
    return group


def caster_fork(w=102, d=78, h=158, cheek=5, axle_y=46, axle_z=23, tire_x=-5, pivot_y=-30, joint_name="joint_sm_tire1_a01_joint_01"):
    mount=s3d.at(s3d.box("swivel_plate",w=w,d=d,h=10),x=0,y=pivot_y,z=h-10)
    cap=s3d.at(s3d.cylinder("swivel",d=d,h=8),x=tire_x,y=pivot_y,z=h-18)
    profile=s3d.poly([(-53,h-20),(0,h-20),(69,32),s3d.arc(center=(46,23),r=23,start=22,end=-158),(-53,h-20)])
    cheek_solid=s3d.extrude("fork_cheek",profile,h=cheek)
    a=s3d.at(cheek_solid, x=tire_x-36,y=0,z=0,rx=90,rz=90)
    b=s3d.transform(s3d.copy(a),x=72-cheek)
    group=s3d.group("caster_fork",mount,cap,a,b)
    s3d.material(group,"brushed_steel",color="#90989e")
    tire=s3d.at(caster_tire(),x=tire_x,y=axle_y,z=-79)
    s3d.joint(joint_name,tire,s3d.local(group,x=-5,y=46,z=23),kind="continuous",axis="+X")
    return s3d.group("caster_fork",group,tire)


def caster_tire(w=68, d=204, h=203, tread_w=52, inner=69, hub=19, recess=12):
    tire=s3d.revolve("rubber",s3d.poly([(inner,-tread_w/2),(d/2-7,-tread_w/2),(d/2,-tread_w/2+7),(d/2,tread_w/2-7),(d/2-7,tread_w/2),(inner,tread_w/2)]))
    rim=s3d.revolve("rim",s3d.poly([(hub,-w/2),(hub+5,-w/2),(hub+5,-recess),(inner-8,-recess),(inner-3,-tread_w/2),(inner+2,-tread_w/2),(inner+2,tread_w/2),(inner-3,tread_w/2),(inner-8,recess),(hub+5,recess),(hub+5,w/2),(hub,w/2)]))
    axle=s3d.at(s3d.cylinder("axle",d=hub*2,h=w),z=-w/2)
    s3d.material(tire,"rubber",color="#25282a")
    s3d.material(rim,"aluminium",color="#a1a6aa")
    s3d.material(axle,"steel",color="#777d83")
    return s3d.group("caster_tire",s3d.transform(s3d.group("wheel",tire,rim,axle),ry=90,z=h/2))


def fixed_wheel_pair(pitch=458):
    wheel=s3d.at(caster_tire(),x=-pitch/2)
    other=s3d.transform(s3d.copy(wheel),mirror="x")
    return s3d.group("fixed_wheel_pair",wheel,other)
