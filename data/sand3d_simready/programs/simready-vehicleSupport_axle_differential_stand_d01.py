import sand3d as s3d
import math


def cradle_stand():
    root = s3d.at(body_01(), x=-82, y=-84, z=79)
    return s3d.assembly("cradle_stand", root)


def body_01(w=1059, foot_d=48, foot_h=45, rail_w=58, rail_h=49, span=800, pitch=277, post_w=45, post_d=70, post_h=980, brace_t=7, brace_d=50, sleeve_d=92, sleeve_l=182):
    feet = s3d.at(s3d.box("feet", w, foot_d, foot_h), on=s3d.grid(nx=1, ny=2, py=span), y=-26, z=6)
    rails = s3d.at(s3d.box("rails", rail_w, span, rail_h), on=s3d.grid(nx=3, px=pitch), y=-26, z=4)
    post = s3d.at(s3d.box("upright", post_w, post_d, post_h), y=357, z=0)
    braces=[]
    for side in (-1, 1):
        path=[(side*330,229,45),(side*28,357,850)]
        brace=s3d.sweep("diagonal", s3d.rect(brace_t,brace_d), path)
        braces.append(brace)
    sleeve=s3d.at(s3d.tube("bearing_sleeve", d=sleeve_d, d_in=sleeve_d-12, h=sleeve_l), y=357-sleeve_l/2, z=1017, rx=-90)
    solid=s3d.group("frame",feet,rails,post,braces,sleeve)
    s3d.material(solid,"painted_metal",color="#69716d")
    a=s3d.at(supportwheel_02(),x=283,y=-419.5,z=-50)
    b=s3d.at(supportwheel_04(),x=282,y=369.5,z=-50)
    c=s3d.at(supportwheel_03(),x=-270,y=369.5,z=-50)
    d=s3d.at(stand_01(),x=-1.5,y=74.5,z=907)
    e=s3d.at(supportwheel_01(),x=-270,y=-419.5,z=-50)
    s3d.joint("joint_supportwheel_02_joint_00",a,on=s3d.local(solid,x=283,y=-424,z=4),kind="continuous",axis="+Z")
    s3d.joint("joint_supportwheel_04_joint_00",b,on=s3d.local(solid,x=283,y=374,z=4),kind="continuous",axis="+Z")
    s3d.joint("joint_supportwheel_03_joint_00",c,on=s3d.local(solid,x=-270,y=374,z=4),kind="continuous",axis="+Z")
    s3d.joint("joint_stand_01_joint_00",d,on=s3d.local(solid,x=0,y=246,z=1014),kind="continuous",axis="-Y")
    s3d.joint("joint_supportwheel_01_joint_00",e,on=s3d.local(solid,x=-270,y=-424,z=4),kind="continuous",axis="+Z")
    return s3d.group("body_01",solid,a,b,c,d,e)


def supportwheel_02(w=32,d=85,h=58,t=3):
    solid=caster_bracket(w=w,d=d,h=h,t=t)
    child=s3d.at(wheel_02(),x=-0.5,y=-26,z=-27)
    s3d.joint("joint_wheel_02_joint_00",child,on=s3d.local(solid,x=13,y=-26,z=10),kind="continuous",axis="+X")
    return s3d.group("supportwheel_02",solid,child)


def caster_bracket(w,d,h,t):
    outline=[(-42,0),(-32,26),(-14,39),(-14,h-t),(-12,h),(5,h),(5,42),(37,39),(d/2,33),(d/2,13),(10,13),(4,16),(-20,4)]
    cheek=s3d.at(s3d.extrude("fork",s3d.poly(outline),h=t),x=-w/2+t,y=0,z=0,rx=90,rz=90)
    twin=s3d.transform(s3d.copy(cheek),x=w-t*3)
    top=s3d.at(s3d.box("caster_bridge",w-t*2,19,t),y=-4,z=h-t)
    ob=s3d.join(top,cheek,twin)
    s3d.material(ob,"steel",color="#8a9091")
    return s3d.group("caster_bracket",ob)


def wheel_02(w=19,d=79):
    ob=caster_wheel(w=w,d=d)
    return s3d.group("wheel_02",ob)


def caster_wheel(w,d):
    ob=s3d.at(s3d.cylinder("wheel",d=d,h=w),x=-w/2,z=d/2,ry=90)
    s3d.hole(ob,d=d/3,on=ob.face("top"))
    s3d.material(ob,"rubber",color="#353936")
    return ob


def supportwheel_04(w=32,d=85,h=58,t=3):
    solid=s3d.group("mount",s3d.transform(caster_bracket(w=w,d=d,h=h,t=t),mirror="y"))
    child=s3d.at(wheel_04(),x=0.5,y=26.5,z=-27)
    s3d.joint("joint_wheel_04_joint_00",child,on=s3d.local(solid,x=14,y=26,z=10),kind="continuous",axis="+X")
    return s3d.group("supportwheel_04",solid,child)


def wheel_04(w=19,d=79):
    return s3d.group("wheel_04",caster_wheel(w=w,d=d))


def supportwheel_03(w=32,d=85,h=58,t=3):
    solid=s3d.group("mount",s3d.transform(caster_bracket(w=w,d=d,h=h,t=t),mirror="y"))
    child=s3d.at(wheel_03(),y=26.5,z=-27)
    s3d.joint("joint_wheel_03_joint_00",child,on=s3d.local(solid,x=-13,y=26,z=10),kind="continuous",axis="+X")
    return s3d.group("supportwheel_03",solid,child)


def wheel_03(w=20,d=79):
    return s3d.group("wheel_03",caster_wheel(w=w,d=d))


def stand_01(frame_w=660,frame_d=120,bar=30,frame_h=168,plate_l=440,plate_h=229,plate_t=7,plate_x=378,plate_y=57,flare=42,slot_w=68,slot_h=177,shaft_d=70,shaft_l=258,handle_d=32,handle_l=819,pivot_w=380,web_t=13):
    bars=[]
    for level in (25,25+frame_h):
        cross=s3d.at(s3d.box("cross_frame",frame_w,web_t,bar),y=172.5,z=level-bar/2)
        end=s3d.at(s3d.cylinder("end_frame",d=bar,h=frame_d),x=frame_w/2,y=52.5,z=level,rx=-90)
        twin=s3d.transform(s3d.copy(end),mirror="x")
        bars.extend([cross,end,twin])
    plate=cradle_plate(l=plate_l,h=plate_h,t=plate_t,flare=flare,slot_w=slot_w,slot_h=slot_h,lean=bar)
    plate=s3d.at(plate,x=plate_x,y=plate_y,z=0,rx=90,rz=105)
    flange=s3d.at(s3d.box("mount_flange",plate_x-frame_w/2+plate_t,plate_t,plate_h),x=(plate_x+frame_w/2)/2,y=plate_y,z=0)
    tab=s3d.at(s3d.box("end_tab",bar,bar*2,bar),x=plate_x+plate_l/4-bar/2,y=plate_y-plate_l,z=bar)
    plate=s3d.group("end_plate",plate,flange,tab)
    twin=s3d.transform(s3d.copy(plate),mirror="x")
    shaft=s3d.at(s3d.tube("pivot_shaft",d=shaft_d,d_in=shaft_d-web_t,h=shaft_l),x=1.5,y=171.5,z=109,rx=-90)
    handle=s3d.at(s3d.cylinder("cross_handle",d=handle_d,h=handle_l),x=1.5-handle_l/2,y=400.5,z=109,ry=90)
    pivot=s3d.extrude("pivot_plate",s3d.rect(pivot_w,frame_h+bar,r=web_t),h=web_t)
    opening=s3d.poly([(-pivot_w/2+bar/2,frame_h/2-bar/2),(-pivot_w/2+bar,frame_h/2),(-bar*2,-bar/2),(-bar*2-web_t,-bar/2)],fillet=web_t/4)
    s3d.pocket(pivot,s3d.mirror(opening,flip="x"),on=pivot.face("top"))
    s3d.pocket(pivot,s3d.rect(pivot_w/3,bar,r=web_t),on=s3d.grid(nx=2,px=pivot_w*2/3,on=pivot.face("top")).move(y=-frame_h/2))
    s3d.hole(pivot,d=80,on=pivot.face("top"))
    pads=s3d.at(s3d.cylinder("hinge_pad",d=bar*1.5,h=bar),on=s3d.grid(nx=2,ny=2,px=frame_w/2,py=frame_h),z=-bar/2)
    pivot=s3d.at(s3d.group("pivot_web",pivot,pads),y=179,z=109,rx=90)
    ob=s3d.group("stand_01",bars,plate,twin,shaft,handle,pivot)
    s3d.material(ob,"painted_metal",color="#747c75")
    return ob


def cradle_plate(l,h,t,flare,slot_w,slot_h,lean):
    ob=s3d.extrude("cradle_plate",s3d.poly([(-l,0),(0,0),(0,h),(-l+flare*2,h),(-l,h+flare),(-l,h-flare),(-l+flare*2,h-flare*2),(-l,flare*2)]),h=t)
    slot=s3d.poly([(-slot_w/2+lean/2,-slot_h/2),(slot_w/2+lean/2,-slot_h/2),(slot_w/2-lean/2,slot_h/2),(-slot_w/2-lean/2,slot_h/2)],fillet=lean/2)
    s3d.pocket(ob,slot,on=s3d.grid(nx=3,px=l/5,on=ob.face("top")).move(x=-l/2+flare,y=h/2))
    return ob


def supportwheel_01(w=32,d=85,h=58,t=5):
    solid=caster_bracket(w=w,d=d,h=h,t=t)
    child=s3d.at(wheel_01(),y=-26,z=-27)
    s3d.joint("joint_wheel_01_joint_00",child,on=s3d.local(solid,x=-14,y=-26,z=10),kind="continuous",axis="+X")
    return s3d.group("supportwheel_01",solid,child)


def wheel_01(w=20,d=79):
    return s3d.group("wheel_01",caster_wheel(w=w,d=d))
