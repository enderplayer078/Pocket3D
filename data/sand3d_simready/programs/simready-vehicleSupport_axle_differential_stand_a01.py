import sand3d as s3d


def lifting_stand():
    root = s3d.at(frame_01(), x=44.5, y=-47, z=23)
    a = s3d.at(joint_01(), x=44.5, y=-523, z=29)
    b = s3d.at(joint_02(), x=251, y=393, z=26)
    c = s3d.at(joint_03(), x=-162, y=393.5, z=26)
    s3d.joint('joint_joint_01_joint_00', a, on=s3d.local(root, x=0.5, y=-473, z=68), kind='continuous', axis='+Z')
    s3d.joint('joint_joint_02_joint_00', b, on=s3d.local(root, x=203.5, y=454, z=68), kind='continuous', axis='+Z')
    s3d.joint('joint_joint_03_joint_00', c, on=s3d.local(root, x=-203.5, y=454, z=68), kind='continuous', axis='+Z')
    return s3d.assembly('lifting_stand', root, a, b, c)


def frame_01(base_w=52, base_l=949, base_h=52, base_y=-25.5, base_z=12, rail_w=49, rail_l=506, rail_h=52, rail_y=-152, rail_z=399, rail_x=30.5, t=7, cross_w=487, cross_d=66, cross_h=37, cross_y=452, cross_z=68, top_w=506, top_d=39, top_h=44, top_y=-4, top_z=451, arm_x=100.5, arm_y=393, arm_z=44, arm_end_y=59, arm_end_z=423, arm_d=58, arm_t=8, inner_x=32, inner_end_x=45, inner_y=43, inner_end_y=-334, brace_end_y=239, brace_end_z=222, post_d=17, post_h=135, post_x=232.5, post_y=-2, rear_y=-315):
    solids=[]
    base=s3d.at(s3d.box('base_spine', w=base_w, d=base_l, h=base_h), y=base_y, z=base_z)
    solids.append(base)
    rail=channel('upper_runner', w=rail_w, d=rail_l, h=rail_h, t=t)
    rail=s3d.at(rail, x=rail_x, y=rail_y, z=rail_z)
    solids.extend([rail,s3d.transform(s3d.copy(rail),mirror='x')])
    cross=s3d.at(angle_rail('base_cross', w=cross_w,d=cross_d,h=cross_h,t=t), y=cross_y,z=cross_z)
    top=s3d.at(angle_rail('raised_cross',w=top_w,d=top_d,h=top_h,t=t),y=top_y,z=top_z)
    solids.extend([cross,top])
    arm=flat_arm('outer_arm',x0=arm_x,y0=arm_y,z0=arm_z,x1=arm_x,y1=arm_end_y,z1=arm_end_z,w=arm_t,d=arm_d)
    inner=flat_arm('inner_arm',x0=inner_x,y0=inner_y,z0=arm_z,x1=inner_end_x,y1=inner_end_y,z1=arm_end_z,w=arm_t,d=arm_d-t)
    brace=flat_arm('shallow_brace',x0=inner_end_x,y0=inner_end_y,z0=arm_z,x1=arm_x,y1=brace_end_y,z1=brace_end_z,w=arm_t,d=arm_d/2)
    for ob in [arm,inner,brace]:
        solids.extend([ob,s3d.transform(s3d.copy(ob),mirror='x')])
    for x,y,z in [(arm_x,arm_y,arm_z),(arm_x,arm_end_y,arm_end_z),(arm_x,brace_end_y,brace_end_z),(inner_end_x,inner_end_y,arm_end_z),(inner_x,inner_y,arm_z)]:
        boss=s3d.at(s3d.cylinder('pivot_boss',d=arm_d/2,h=arm_t*2),x=x-arm_t,y=y,z=z,ry=90)
        solids.extend([boss,s3d.transform(s3d.copy(boss),mirror='x')])
    for y,z in [(arm_end_y,arm_end_z),(arm_y,arm_z),(inner_y,arm_z)]:
        shaft=s3d.at(s3d.cylinder('cross_axle',d=post_d,h=arm_x*2),x=-arm_x,y=y,z=z,ry=90)
        solids.append(shaft)
    for x,y,z in [(post_x,post_y,top_z+t),(0,rear_y,rail_z+rail_h)]:
        post=s3d.at(post_support(d=post_d,h=post_h,t=t),x=x,y=y,z=z)
        solids.append(post)
        if x:
            solids.append(s3d.transform(s3d.copy(post),mirror='x'))
    for x,y in [(0,inner_end_y-rail_y*0+rail_y+base_z),(post_x-arm_d/2,cross_y),(-post_x+arm_d/2,cross_y)]:
        pad=s3d.at(s3d.box('caster_mount',w=arm_d+t*2,d=arm_d+t*2,h=t),x=x,y=y,z=cross_z-t)
        solids.append(pad)
    for ob in solids:
        s3d.material(ob,'painted_metal',color='#626b70')
    return s3d.group('frame_01',*solids)


def channel(name,w,d,h,t):
    ob=s3d.box(name,w=w,d=d,h=h)
    tool=s3d.at(s3d.box('channel_void',w=w-t,d=d+t,h=h),x=-t/2,z=-t)
    return s3d.cut(ob,tool)


def angle_rail(name,w,d,h,t):
    ob=s3d.box(name,w=w,d=d,h=h)
    tool=s3d.at(s3d.box('angle_void',w=w+t,d=d,h=h),y=t,z=t)
    return s3d.cut(ob,tool)


def flat_arm(name,x0,y0,z0,x1,y1,z1,w,d):
    return s3d.loft(name,s3d.at(s3d.rect(w=w,d=d),x=x0,y=y0,z=z0),s3d.at(s3d.rect(w=w,d=d),x=x1,y=y1,z=z1))


def post_support(d,h,t):
    stem=s3d.cylinder('upright',d=d,h=h)
    neck=s3d.at(s3d.cylinder('short_stem',d=d/2,h=d*2),z=h-t)
    plate=s3d.at(s3d.box('tilted_saddle',w=d*2,d=d*4,h=t/2),z=h+d*2,ry=30)
    return s3d.join(stem,neck,plate)


def joint_01(w=45,d=50,h=61,t=3,axle_y=-19):
    solid=caster_fork(w=w,d=d,h=h,t=t,axle_y=axle_y)
    wheel=s3d.at(wheel_01(),y=axle_y,z=-30)
    part=s3d.group('joint_01',solid,wheel)
    s3d.joint('joint_wheel_01_joint_00',wheel,on=s3d.local(part,x=0.5,y=-19,z=5),kind='continuous',axis='-X')
    return part


def caster_fork(w,d,h,t,axle_y,axle_x=0):
    cap=s3d.at(s3d.cylinder('swivel',d=w,h=t*2),x=axle_x,y=d/2-w/2,z=h-t*2)
    profile=s3d.poly([(axle_y-w/5,0),(axle_y+w/5,0),(d/2-w/8,h/2),(d/2-w/8,h-t*3),(axle_y-w/5,h-t*3)])
    cheek=s3d.at(s3d.extrude('fork_cheek',profile,h=t),x=axle_x+w*0.6/2,rx=90,rz=90)
    twin=s3d.transform(s3d.copy(cheek),x=-w*0.6)
    bridge=s3d.at(s3d.box('fork_bridge',w=w*0.6+t,d=w-t*2,h=t),x=axle_x,y=d/2-w/2,z=h-t*3)
    ob=s3d.join(cap,cheek,twin,bridge)
    if d>w:
        brake=s3d.at(s3d.box('brake_pedal',w=w/3,d=d,h=t),x=axle_x+w/3,z=0)
        ob=s3d.join(ob,brake)
    s3d.material(ob,'steel',color='#81878a')
    return ob


def wheel_01(w=25,d=70):
    ob=wheel_solid(w=w,d=d)
    return s3d.group('wheel_01',ob)


def wheel_solid(w,d):
    ob=s3d.cylinder('wheel',d=d,h=w)
    s3d.fillet(ob,r=w/5,edges='top bottom')
    s3d.material(ob,'rubber',color='#34393b')
    return s3d.at(ob,x=-w/2,z=d/2,ry=90)


def joint_02(w=50,d=72,h=64,t=5):
    solid=caster_fork(w=w,d=d,h=h,t=t,axle_y=-8)
    wheel=s3d.at(wheel_02(),x=-3,y=-8,z=-27)
    part=s3d.group('joint_02',solid,wheel)
    s3d.joint('joint_wheel_02_joint_00',wheel,on=s3d.local(part,x=-3,y=-8,z=8),kind='continuous',axis='-X')
    return part


def wheel_02(w=24,d=70):
    return s3d.group('wheel_02',wheel_solid(w=w,d=d))


def joint_03(w=50,d=73,h=64,t=5,axle_x=2.5,axle_y=-8.5):
    solid=caster_fork(w=w,d=d,h=h,t=t,axle_y=axle_y)
    solid=s3d.transform(solid,mirror='x',x=axle_x)
    wheel=s3d.at(wheel_03(),x=axle_x,y=axle_y,z=-27)
    part=s3d.group('joint_03',solid,wheel)
    s3d.joint('joint_wheel_03_joint_00',wheel,on=s3d.local(part,x=3,y=-8.5,z=8),kind='continuous',axis='-X')
    return part


def wheel_03(w=25,d=70):
    return s3d.group('wheel_03',wheel_solid(w=w,d=d))
