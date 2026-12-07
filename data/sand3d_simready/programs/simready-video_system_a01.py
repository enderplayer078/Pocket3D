import sand3d as s3d
import math


def imaging_station():
    root = s3d.at(cabinet_mast(), x=-0.5, z=115)
    a = s3d.at(caster_a(), x=354.5, y=216.5, z=19)
    b = s3d.at(caster_b(), x=356, y=-215, z=19)
    c = s3d.at(caster_c(), x=-295, y=216.5, z=19)
    d = s3d.at(caster_d(), x=-295, y=-213.5, z=19)
    p = s3d.at(panel_brace_a(), x=-82, y=-254, z=1034)
    q = s3d.at(panel_brace_b(), x=-82.5, y=254, z=1034)
    arm = s3d.at(overhead_arm(), x=-82.5, y=-452, z=1712)
    button = s3d.at(control_button(), x=-131.5, y=171, z=729)
    cam = s3d.at(mast_camera_swivel(), x=74, y=-0.5, z=1536)
    s3d.joint('joint_wheel_02_joint_00', a, s3d.local(root, x=323.5, y=215, z=11), kind='continuous', axis='+Z')
    s3d.joint('joint_wheel_01_joint_00', b, s3d.local(root, x=323.5, y=-215, z=11), kind='continuous', axis='+Z')
    s3d.joint('joint_wheel_03_joint_00', c, s3d.local(root, x=-326.5, y=215, z=11), kind='continuous', axis='+Z')
    s3d.joint('joint_wheel_04_joint_00', d, s3d.local(root, x=-326.5, y=-215, z=11), kind='continuous', axis='+Z')
    s3d.joint('joint_extenderLeft_01_joint_00', p, s3d.local(root, x=-81.5, y=-127, z=919), axis='+Z', range=(-45,45))
    s3d.joint('joint_extenderRight_01_joint_00', q, s3d.local(root, x=-81.5, y=127, z=919), axis='+Z', range=(-45,45))
    s3d.joint('joint_fieldArm_01_joint_00', arm, s3d.local(root, x=-81.5, z=1658), kind='continuous', axis='+Z')
    s3d.joint('joint_button_01_joint_00', button, s3d.local(root, x=-131.5, y=171, z=624), axis='+Y', range=(-28,0))
    s3d.joint('joint_cameraRotator_01_joint_00', cam, s3d.local(root, x=73.5, z=1421), axis='+Z', range=(-90,90))
    return s3d.assembly('imaging_station', root,a,b,c,d,p,q,arm,button,cam)


def cabinet_mast(w=454,d=530,cabinet_h=582,radius=55,mast_w=95,mast_d=115,mast_h=1038,tray_w=395,tray_d=528,tray_t=35,foot_w=747,foot_d=82,foot_h=42,wall=3,floor=38):
    cabinet = s3d.at(s3d.extrude('cabinet',s3d.rect(w=w,d=cabinet_h,r=radius),h=d),rx=90,x=0.5,y=d/2,z=floor+cabinet_h/2)
    s3d.material(cabinet,'painted_metal',color='#d5d9da')
    mast = s3d.shell(s3d.box('mast',w=mast_w,d=mast_d,h=mast_h),t=wall,open='+X +Z -Z')
    mast = s3d.at(mast,x=-81.5,z=621)
    s3d.material(mast,'aluminium',color='#90999e')
    tray = s3d.at(s3d.extrude('tray',s3d.rect(w=tray_w,d=tray_d,r=radius),h=tray_t),x=28.5,z=784)
    s3d.material(tray,'plastic',color='#b7c0c4')
    lower = s3d.at(s3d.box('tray_lower_support',w=128,d=300,h=12),x=124,z=733)
    s3d.material(lower,'aluminium',color='#a5adb0')
    pedestal = s3d.at(s3d.box('tray_pedestal',w=100,d=146,h=81),x=-135,z=702)
    s3d.material(pedestal,'painted_metal',color='#aeb8bd')
    feet = s3d.at(s3d.extrude('base_feet',s3d.poly([(-foot_w/2,-foot_d/2),(foot_w/2,-foot_d/2),(foot_w/2-foot_h,foot_d/2),(-foot_w/2+foot_h,foot_d/2)]),h=foot_h),on=s3d.grid(nx=1,ny=2,py=414),z=5)
    s3d.material(feet,'aluminium',color='#a5adb0')
    rails = s3d.at(s3d.box('base_rail',w=foot_d/4,d=414,h=foot_h),on=s3d.grid(nx=2,px=w),z=5)
    s3d.material(rails,'aluminium',color='#a5adb0')
    shelf = s3d.at(s3d.cylinder('camera_shelf',d=155,h=12),x=74,z=1396)
    support = s3d.at(s3d.box('shelf_mount',w=110,d=70,h=35),x=-10,z=1380)
    s3d.material(shelf,'aluminium',color='#a5adb0')
    s3d.material(support,'aluminium',color='#a5adb0')
    return s3d.group('cabinet_mast',cabinet,mast,tray,lower,pedestal,feet,rails,shelf,support)


def caster_a(w=105,d=37,h=107):
    solid = caster_fork(w=w,d=d,h=h)
    child = s3d.at(tire_a(),x=-8,y=-2,z=-19)
    s3d.joint('joint_tire_02_joint_00',child,s3d.local(solid,x=-8.5,y=-1.5,z=25),kind='continuous',axis='+Y')
    return s3d.group('caster_a',solid,child)


def caster_fork(w,d,h):
    fork = s3d.extrude('fork',s3d.poly([(-w/2,h),(-w/2,h*0.72),(-w*0.2,0),(w/2,h*0.15),(w/2,h*0.35),(-w*0.1,h)]),h=d)
    fork = s3d.at(fork,rx=90,y=d/2)
    s3d.material(fork,'chrome',color='#a0a6aa')
    return fork


def tire_a(w=89,d=59,h=90):
    solid = tire_shape(w=w,d=d,h=h)
    return s3d.group('tire_a',solid)


def tire_shape(w,d,h):
    tire = s3d.at(s3d.cylinder('tire',d=w,h=d),rx=90,y=d/2,z=h/2)
    s3d.fillet(tire,r=d/8)
    s3d.material(tire,'rubber',color='#353a3d')
    return tire


def caster_b(w=108,d=34,h=107):
    solid = caster_fork(w=w,d=d,h=h)
    child = s3d.at(tire_b(),x=-9.5,y=0.5,z=-19)
    s3d.joint('joint_tire_01_joint_00',child,s3d.local(solid,x=-10,y=0,z=25),kind='continuous',axis='+Y')
    return s3d.group('caster_b',solid,child)


def tire_b(w=89,d=59,h=90):
    return s3d.group('tire_b',tire_shape(w=w,d=d,h=h))


def caster_c(w=106,d=37,h=107):
    solid = caster_fork(w=w,d=d,h=h)
    child = s3d.at(tire_c(),x=-8.5,y=-2,z=-19)
    s3d.joint('joint_tire_03_joint_00',child,s3d.local(solid,x=-9,y=-1.5,z=25),kind='continuous',axis='+Y')
    return s3d.group('caster_c',solid,child)


def tire_c(w=89,d=59,h=90):
    return s3d.group('tire_c',tire_shape(w=w,d=d,h=h))


def caster_d(w=106,d=37,h=107):
    solid = caster_fork(w=w,d=d,h=h)
    child = s3d.at(tire_d(),x=-8.5,y=-1,z=-19)
    s3d.joint('joint_tire_04_joint_00',child,s3d.local(solid,x=-9,y=-1.5,z=25),kind='continuous',axis='+Y')
    return s3d.group('caster_d',solid,child)


def tire_d(w=89,d=59,h=90):
    return s3d.group('tire_d',tire_shape(w=w,d=d,h=h))


def panel_brace_a(w=44,d=298,h=257):
    solid = brace_shape(w=w,d=d,h=h,sign=-1)
    child = s3d.at(panel_link_a(),x=53,y=-126.5,z=205)
    part = s3d.group('panel_brace_a',solid,child)
    s3d.joint('joint_extender_01_joint_00',child,s3d.local(part,y=-126,z=256),axis='+Z',range=(-179,0))
    return part


def brace_shape(w,d,h,sign):
    profile = s3d.poly([(-d/2,h),(-d/2+w,h),(d/2,w),(d/2,0),(d/2-w,0),(-d/2,h-w)])
    brace = s3d.at(s3d.extrude('diagonal_brace',profile,h=w),rx=90)
    brace = s3d.transform(brace,rz=90,x=-w/2)
    if sign>0:
        brace = s3d.transform(brace,mirror='y')
    s3d.material(brace,'painted_metal',color='#a9b3b9')
    return brace


def panel_link_a(w=150,d=43,h=91):
    solid = link_shape(w=w,d=d,h=h)
    child = s3d.at(panel_swivel_a(),x=71,z=65)
    s3d.joint('joint_rotatorMonitor_01_joint_00',child,s3d.local(solid,x=53,z=91),axis='+Z',range=(-90,90))
    return s3d.group('panel_link_a',solid,child)


def link_shape(w,d,h):
    beam = s3d.at(s3d.box('panel_link',w=w,d=d,h=d),z=h-d)
    hinge = s3d.at(s3d.cylinder('link_hinge',d=d,h=h),x=-w/2+d/2)
    s3d.join(beam,hinge)
    s3d.material(beam,'painted_metal',color='#abb6ba')
    return beam


def panel_swivel_a(w=88,d=57,h=31):
    solid = s3d.box('panel_swivel',w=w,d=d,h=h)
    s3d.material(solid,'aluminium',color='#929b9e')
    child = s3d.at(monitor_a(),x=62.5,y=0.5,z=-143)
    s3d.joint('joint_monitor_01_joint_00',child,s3d.local(solid,x=31,y=0.5,z=18),axis='+Y',range=(-20,20))
    return s3d.group('panel_swivel_a',solid,child)


def monitor_a(w=101,d=470,h=313,plate=24,back_w=34,back_d=312,back_h=174):
    plate_ob = s3d.at(s3d.box('panel',w=plate,d=d,h=h),x=w/2-plate/2)
    back = s3d.at(s3d.box('rear_case',w=back_w,d=back_d,h=back_h),x=w/2-plate-back_w/2+1,z=(h-back_h)/2)
    s3d.join(plate_ob,back)
    s3d.material(plate_ob,'plastic',color='#555e64')
    screen = s3d.at(s3d.box('display',w=2,d=d-18,h=h-18),x=w/2,z=9)
    s3d.material(screen,'glass',color='#17282e',roughness=0.22)
    return s3d.group('monitor_a',plate_ob,screen)


def panel_brace_b(w=43,d=298,h=257):
    solid = brace_shape(w=w,d=d,h=h,sign=1)
    child = s3d.at(panel_link_b(),x=52,y=126.5,z=205)
    part = s3d.group('panel_brace_b',solid,child)
    s3d.joint('joint_extender_02_joint_00',child,s3d.local(part,x=0.5,y=126,z=256),axis='+Z',range=(0,179))
    return part


def panel_link_b(w=153,d=43,h=91):
    solid = link_shape(w=w,d=d,h=h)
    child = s3d.at(panel_swivel_b(),x=74,z=65)
    s3d.joint('joint_rotatorMonitor_02_joint_00',child,s3d.local(solid,x=54.5,y=-0.5,z=91),axis='+Z',range=(-90,90))
    return s3d.group('panel_link_b',solid,child)


def panel_swivel_b(w=89,d=57,h=31):
    solid = s3d.box('panel_swivel',w=w,d=d,h=h)
    s3d.material(solid,'aluminium',color='#929b9e')
    child = s3d.at(monitor_b(),x=61,y=-1,z=-144)
    s3d.joint('joint_monitor_02_joint_00',child,s3d.local(solid,x=29.5,y=-0.5,z=18),axis='+Y',range=(-20,20))
    return s3d.group('panel_swivel_b',solid,child)


def monitor_b(w=101,d=469,h=315,plate=24,back_w=34,back_d=312,back_h=174):
    plate_ob = s3d.at(s3d.box('panel',w=plate,d=d,h=h),x=w/2-plate/2)
    back = s3d.at(s3d.box('rear_case',w=back_w,d=back_d,h=back_h),x=w/2-plate-back_w/2+1,z=(h-back_h)/2)
    s3d.join(plate_ob,back)
    s3d.material(plate_ob,'plastic',color='#555e64')
    screen = s3d.at(s3d.box('display',w=2,d=d-18,h=h-18),x=w/2,z=9)
    s3d.material(screen,'glass',color='#17282e',roughness=0.22)
    return s3d.group('monitor_b',plate_ob,screen)


def overhead_arm(w=67,d=972,h=143,beam_w=41,beam_h=59):
    beam = s3d.at(s3d.box('overhead_beam',w=beam_w,d=d-w,h=beam_h),z=h-beam_h-5)
    ends = s3d.at(s3d.cylinder('arm_pivot',d=w,h=h),on=s3d.grid(nx=1,ny=2,py=d-w))
    s3d.join(beam,ends)
    s3d.material(beam,'painted_metal',color='#bdc7cb')
    child = s3d.at(elbow(),y=-484.5,z=-72)
    s3d.joint('joint_fieldArmRotator_01_joint_00',child,s3d.local(beam,x=0.5,y=-452,z=1),kind='continuous',axis='+Z')
    return s3d.group('overhead_arm',beam,child)


def elbow(w=79,d=133,h=80):
    solid = s3d.at(s3d.cylinder('elbow',d=w,h=h),y=d/2-w/2)
    tab = s3d.at(s3d.box('elbow_tab',w=w/2,d=d-w/2,h=h/2),y=-w/4,z=h/4)
    s3d.join(solid,tab)
    s3d.material(solid,'painted_metal',color='#a9b6bc')
    child = s3d.at(outer_arm(),y=-274.5,z=8)
    s3d.joint('joint_fieldArm_02_joint_00',child,s3d.local(solid,x=0.5,y=-27.5,z=42),axis='+X',range=(0,90))
    return s3d.group('elbow',solid,child)


def outer_arm(w=75,d=562,h=69,beam_w=38,beam_h=58):
    solid = s3d.at(s3d.box('outer_beam',w=beam_w,d=d,h=beam_h),z=(h-beam_h)/2)
    s3d.material(solid,'painted_metal',color='#bbc6ca')
    child = s3d.at(end_elbow(),y=-284.5,z=-142)
    s3d.joint('joint_fieldArmRotator_02_joint_00',child,s3d.local(solid,x=0.5,y=-247,z=31),axis='+X',range=(0,45))
    return s3d.group('outer_arm',solid,child)


def end_elbow(w=85,d=111,h=210,hinge_d=67):
    solid = s3d.at(s3d.cylinder('end_housing',d=hinge_d,h=h),y=-22)
    cap = s3d.at(s3d.box('elbow_step',w=w,d=d/2,h=hinge_d),y=d/4,z=h-hinge_d)
    s3d.join(solid,cap)
    s3d.material(solid,'painted_metal',color='#a4b2b9')
    child = s3d.at(hanging_arm(),y=-20,z=-344)
    s3d.joint('joint_cameraArm_02_joint_00',child,s3d.local(solid,x=0.5,y=-22.5,z=0),kind='continuous',axis='+Z')
    return s3d.group('end_elbow',solid,child)


def hanging_arm(w=83,d=75,h=400,shaft_w=39,shaft_d=70):
    solid = s3d.box('hanging_shaft',w=shaft_w,d=shaft_d,h=h)
    mount = s3d.at(s3d.box('camera_mount',w=w,d=d/2,h=shaft_w),x=(w-shaft_w)/2,z=18)
    s3d.join(solid,mount)
    s3d.material(solid,'painted_metal',color='#aab7be')
    child = s3d.at(distal_camera(),x=79,y=-28.5,z=-64)
    s3d.joint('joint_camera_02_joint_00',child,s3d.local(solid,x=10.5,y=-2.5,z=37),kind='continuous',axis='+X')
    return s3d.group('hanging_arm',solid,child)


def distal_camera(w=137,d=198,h=142,barrel_d=85,barrel_h=174):
    solid = s3d.at(s3d.cylinder('camera_barrel',d=barrel_d,h=barrel_h),rx=90,x=25.5,y=d/2,z=95)
    s3d.material(solid,'plastic',color='#afb9be')
    lens = s3d.at(s3d.cylinder('camera_lens',d=barrel_d-12,h=4),rx=90,x=25.5,y=-d/2+4,z=95)
    s3d.material(lens,'glass',color='#14282c',roughness=0.16)
    foot = s3d.at(s3d.cylinder('camera_foot',d=70,h=22),x=25.5,y=-2,z=0)
    s3d.material(foot,'painted_metal',color='#8c979c')
    return s3d.group('distal_camera',solid,lens,foot)


def control_button(w=27,d=20,h=15):
    solid = s3d.box('button',w=w,d=d,h=h)
    s3d.material(solid,'plastic',color='#247c83')
    return s3d.group('control_button',solid)


def mast_camera_swivel(w=158,d=159,h=140,t=10,top_d=115,opening_w=78):
    solid = s3d.cone('camera_swivel_base',d=w,h=h,d2=top_d)
    solid = s3d.shell(solid,t=t,open='top')
    opening = s3d.at(s3d.box('cradle_opening',w=w,d=opening_w,h=h-t),x=w/2,z=t)
    s3d.cut(solid,opening)
    s3d.material(solid,'painted_metal',color='#a9b5bb')
    child = s3d.at(mast_camera(),x=11,y=1.5,z=46)
    s3d.joint('joint_camera_01_joint_00',child,s3d.local(solid,x=6,y=0.5,z=101),axis='+Y',range=(-120,35))
    return s3d.group('mast_camera_swivel',solid,child)


def mast_camera(w=116,d=68,h=115):
    solid = s3d.at(s3d.cylinder('mast_camera',d=d,h=h),ry=22,x=-20,z=0)
    s3d.material(solid,'plastic',color='#b5c1c6')
    lens = s3d.at(s3d.cylinder('lens',d=d-10,h=3),ry=22,x=-20+h*math.sin(math.radians(22)),z=h*math.cos(math.radians(22)))
    s3d.material(lens,'glass',color='#172c32')
    return s3d.group('mast_camera',solid,lens)
