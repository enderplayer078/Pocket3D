import sand3d as s3d


def blade_tool():
    body = s3d.at(body_01(), x=-28.5, y=0, z=0)
    return s3d.assembly('blade_tool', body)


def body_01(axis_h=14.75, main_w=31, main_h=24, rear=-89, shoulder=20, neck_end=52, blade_end=136, blade_w=14, blade_t=1, rim_w=35, rim_h=29, neck_w=25, neck_h=20, nub_d=15, nub_l=8, guard_d=2,slot_w=7,skin=1.2):
    g=nub_l/2
    length=neck_end-shoulder-slot_w+blade_t
    housing = s3d.loft('housing', s3d.station(z=rear,w=main_w,d=main_h,x=-blade_t/2), s3d.station(z=rear+blade_w,w=main_w,d=main_h,x=-blade_t/2), s3d.station(z=shoulder-g,w=main_w-g+blade_t,d=main_h,x=-blade_t))
    housing=s3d.shell(housing,t=skin,open='start end')
    housing = s3d.at(housing, rx=-90, z=axis_h)
    rim = s3d.loft('shoulder', s3d.station(z=shoulder-g,w=main_w-g+blade_t,d=main_h,x=-blade_t), s3d.station(z=shoulder+blade_t,w=rim_w,d=rim_h), s3d.station(z=shoulder+slot_w,w=rim_w,d=rim_h))
    rim = s3d.at(rim, rx=-90, z=axis_h)
    neck = s3d.shell(s3d.extrude('neck', s3d.ellipse(w=neck_w,d=neck_h), h=length),t=g,open='top bottom')
    s3d.pocket(neck,s3d.slot(l=blade_w,d=slot_w),depth=neck_w,on=s3d.bbox(neck,'+Y').move(y=blade_w-length/2).turn(rz=90))
    neck = s3d.at(neck, rx=-90, y=shoulder+slot_w-blade_t, z=axis_h)
    cap = s3d.at(s3d.extrude('rear_rim', s3d.ellipse(w=main_w,d=main_h+blade_t), h=guard_d+blade_t), rx=-90, y=rear-guard_d, z=axis_h)
    nub = s3d.fillet(s3d.cylinder('nub', d=nub_d,h=nub_l+blade_t),r=guard_d)
    nub=s3d.at(nub, rx=-90,y=rear-nub_l-guard_d,z=axis_h)
    blade = s3d.at(s3d.extrude('blade',s3d.poly([(-blade_w/2,shoulder+g),(blade_w/2,shoulder+g),(blade_w/2,blade_end-nub_l-guard_d),(-blade_w/2,blade_end)]),h=blade_t),z=axis_h-blade_t/2)
    guard = s3d.wire('guard',path=[(-neck_w/2+guard_d,neck_end-g-blade_t,axis_h-g),(-neck_w,neck_end-g-blade_t,axis_h-g),(-main_w/2,neck_end+nub_l,axis_h-g),(nub_l,neck_end+nub_l,axis_h-g),(nub_l,neck_end+nub_l,axis_h+g),(-main_w/2,neck_end+nub_l,axis_h+g),(-neck_w,neck_end-g-blade_t,axis_h+g),(-neck_w,neck_end-g-blade_t,axis_h+g*3)],d=guard_d)
    mount = s3d.at(s3d.box('rear_mount',w=blade_w,d=blade_w,h=nub_l),x=-main_w/2,y=rear+nub_l+g,z=axis_h-nub_l/2)
    housing=s3d.join(housing,rim,neck,cap,nub,blade,guard,mount)
    s3d.material(housing,kind='steel',color='#777b7d')
    rail = s3d.at(trigger_01(), x=-22.5,y=-28.5,z=10)
    root = s3d.group('body_01',housing,rail)
    s3d.joint('joint_trigger_01_joint_00',rail,on=s3d.local(root,x=-18.5,y=-72,z=13),kind='revolute',axis='+Z',range=(-5,1.6))
    return root


def trigger_01(h=10,t=1,pin_d=3):
    outline=s3d.poly([(-1,-47.5),(5,-47.5),(7,-45.5),(6,-42.5),(2,-36.5),(-3,44.5),(-6,47.5),(-11,47.5),(-12,45.5),(-8,37.5)],fillet=t)
    bottom=s3d.extrude('rail_bottom',outline,h=t)
    top=s3d.at(s3d.extrude('rail_top',outline,h=t),z=h-t)
    wall=s3d.extrude('rail_wall',s3d.stroke(s3d.spline([(-1,-45.5),(-8,37.5),(-11.5,44.5),(-11,47)]),t=t),h=h)
    pin=s3d.at(s3d.cylinder('pivot_pin',d=pin_d,h=h),x=4,y=-43.5)
    block=s3d.at(s3d.box('actuator',w=10,d=5,h=4),x=7,y=-24,z=(h-4)/2)
    s3d.material([bottom,top,wall,pin,block],kind='steel',color='#62676a')
    return s3d.group('trigger_01',bottom,top,wall,pin,block)
