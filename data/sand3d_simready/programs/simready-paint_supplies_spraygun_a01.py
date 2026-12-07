import sand3d as s3d


def spray_gun():
    root = s3d.at(body_01(), x=14, y=-6, z=0)
    return s3d.assembly('spray_gun', root)


def body_01(base_w=42, base_d=101, base_h=18, grip_w=12, gun_z=114, gun_d=28, cup_d=66, cup_h=75, tilt=23, neck_d=18, neck_h=15, funnel_h=22, lid_d=75, lid_h=6):
    outline = s3d.poly([(-base_w/2,-base_d/2),(base_w/2,-base_d/2),(base_w/2,(base_d-base_w)/2),s3d.arc(center=(0,(base_d-base_w)/2),r=base_w/2,start=0,end=180)])
    base = s3d.extrude('base', outline, h=base_h)
    base = s3d.split(base, s3d.local(base, z=14, rx=5), keep='below')
    base = s3d.at(s3d.soften(base,r=2), y=neck_d+1)
    grip = s3d.extrude('grip', s3d.poly([(lid_h,gun_z-neck_h),(gun_d,gun_z-neck_h),(base_w,gun_d),(neck_d,gun_d)]), h=grip_w)
    grip = s3d.at(s3d.fillet(grip,r=2), x=-grip_w/2, rx=90, rz=90)
    foot = s3d.at(s3d.cylinder('air_inlet', d=grip_w, h=neck_h+lid_h), y=46, z=base_h-1, rx=tilt)
    nut = s3d.at(s3d.extrude('inlet_nut',s3d.polygon(n=6,d=neck_d),h=4), y=46,z=base_h-1)
    housing = s3d.extrude('housing', s3d.poly([(-funnel_h,gun_z-neck_h),(-funnel_h,gun_z+neck_h),(-grip_w,gun_z+gun_d),(lid_h/2,gun_z+gun_d+lid_h),(lid_h,gun_z+funnel_h),(-lid_h,gun_z+gun_d),(-lid_h,gun_z+neck_h),(neck_h,gun_z+neck_h),(neck_h,gun_z),(base_w,gun_z+lid_h/2),(base_w,gun_z-lid_h),(neck_h,gun_z-neck_h-lid_h),(0,gun_z-neck_h)]), h=grip_w)
    housing = s3d.at(s3d.soften(housing,r=1.5), x=-grip_w/2, rx=90, rz=90)
    barrel = s3d.at(s3d.cylinder('barrel', d=funnel_h, h=funnel_h), y=-funnel_h, z=gun_z+2, rx=90)
    nozzle = s3d.cylinder('nozzle_ring', d=gun_d+2, h=14)
    nozzle = s3d.at(s3d.fillet(nozzle,r=1), y=-38, z=gun_z+1, rx=90)
    cap = s3d.at(s3d.cone('nozzle_cap', d=24, d2=neck_d, h=10), y=-51, z=gun_z, rx=90)
    tips = s3d.at(s3d.box('air_horn', w=grip_w/2, d=lid_h, h=grip_w), on=s3d.grid(nx=1, ny=2, py=neck_d))
    tips = s3d.transform(s3d.join(tips[0],tips[1]), rx=90, y=-base_w-base_h+2, z=gun_z)
    rear = s3d.cylinder('rear_stem', d=lid_h, h=neck_h+lid_h)
    rear_cap = s3d.at(s3d.cylinder('rear_knob',d=grip_w,h=lid_h+2),z=neck_h-1)
    rear = s3d.at(s3d.join(rear,rear_cap), y=grip_w, z=gun_z+neck_h, rx=-75)
    feed = s3d.at(s3d.cylinder('feed', d=neck_d-2, h=funnel_h), y=-33, z=124, rx=-tilt)
    collar = s3d.at(s3d.cylinder('feed_collar', d=neck_d+2,h=4), y=-funnel_h-1,z=gun_z+gun_d,rx=-tilt)
    neck = s3d.cylinder('neck', d=neck_d, h=neck_h)
    funnel = s3d.at(s3d.cone('funnel', d=neck_d, d2=cup_d, h=funnel_h), z=neck_h-1)
    cup = s3d.cylinder('cup', d=cup_d, h=cup_h)
    cup = s3d.at(s3d.fillet(cup,r=4,edges='bottom'), z=neck_h+funnel_h-2)
    lid_z = neck_h+funnel_h+cup_h-3
    lid = s3d.at(s3d.cylinder('lid', d=lid_d, h=8), z=lid_z)
    cutters = s3d.at(s3d.box('rim_notch',w=4,d=3,h=lid_h),on=s3d.ring(n=32,r=lid_d/2),z=lid_z-1)
    lid = s3d.cut(lid,cutters)
    crown = s3d.at(s3d.dome('lid_crown', d=lid_d-1, h=lid_h), z=neck_h+funnel_h+cup_h+lid_h-4)
    button = s3d.at(s3d.cylinder('lid_button', d=grip_w, h=lid_h+2), z=neck_h+funnel_h+cup_h+lid_h*2-5)
    cup_group = s3d.at(s3d.join(neck, funnel, cup, lid, crown, button), y=-funnel_h, z=gun_z+gun_d+2, rx=-tilt)
    ledge = s3d.at(s3d.extrude('ledge', s3d.poly([(-grip_w/2,gun_z/2),(neck_h,gun_z/2+grip_w),(neck_h,gun_z/2)]), h=grip_w), x=-grip_w/2, rx=90, rz=90)
    fixed = s3d.join(base, grip, foot, nut, housing, barrel, nozzle, cap, tips, rear, feed, collar, cup_group, ledge)
    solids = s3d.group('fixed', fixed)
    s3d.material(solids, 'aluminium', color='#929698')
    knob = s3d.at(knob_01(), x=grip_w/2, y=5, z=107)
    trigger = s3d.at(switch_01(), x=0, y=-16, z=63)
    s3d.joint('joint_knob_01_joint_00', knob, s3d.local(solids, x=13, y=5, z=114), kind='continuous', axis='+X')
    s3d.joint('joint_switch_01_joint_00', trigger, s3d.local(solids, x=0, y=-10, z=134), kind='revolute', axis='+X', range=(0,20))
    return s3d.group('body_01', solids, knob, trigger)


def knob_01(w=10, d=14):
    knob = s3d.at(s3d.cylinder('knob', d=d, h=w), z=d/2, ry=90)
    s3d.material(knob, 'steel', color='#686c70')
    return s3d.group('knob_01', knob)


def switch_01(w=15, h=77, t=1.2, depth=8):
    profile = s3d.poly([(-w/2,depth/2),(-w/2,-depth/2),(w/2,-depth/2),(w/2,depth/2),(w/2-t,depth/2),(w/2-t,-depth/2+t),(-w/2+t,-depth/2+t),(-w/2+t,depth/2)])
    paddle = s3d.sweep('trigger_paddle', profile, path=s3d.spline([(0,-11,2),(0,-3,9),(0,0,22),(0,0,h/2),(0,1,h*0.57)]))
    arm_profile = s3d.poly([(-depth/2,h/2), (1,h-3), s3d.arc(center=(4,h-3),r=3,start=180,end=0), (depth/2,h/2)])
    arm = s3d.at(s3d.extrude('trigger_arm', arm_profile, h=t), x=-w/2, rx=90, rz=90)
    other = s3d.transform(s3d.copy(arm), mirror='x')
    trigger = s3d.group('trigger', paddle, arm, other)
    s3d.material(trigger, 'steel', color='#797e82')
    return s3d.group('switch_01', trigger)
