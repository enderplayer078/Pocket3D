import sand3d as s3d


def monitor():
    root = s3d.at(panel_body(), x=-2.5, y=-6.5, z=0)
    a = s3d.at(side_key_five(), x=-92,y=-12.5,z=42)
    b = s3d.at(front_key_two(), x=60,y=27.5,z=43)
    c = s3d.at(side_key_one(), x=89.5,y=-6.5,z=78)
    d = s3d.at(front_key_four(), x=11.5,y=27,z=42)
    e = s3d.at(front_key_one(), x=70.5,y=27.5,z=43)
    f = s3d.at(front_key_three(), x=49.5,y=27.5,z=43)
    g = s3d.at(control_knob(), x=-101,y=36,z=11)
    i = s3d.at(side_key_four(), x=-92,y=-18,z=84)
    j = s3d.at(front_key_six(), x=-16.5,y=27,z=42)
    k = s3d.at(side_key_three(), x=89.5,y=0.5,z=31)
    l = s3d.at(side_key_two(), x=89.5,y=-2,z=46)
    m = s3d.at(front_key_five(), x=-2.5,y=27,z=42)
    s3d.joint("joint_buttonSide_05_joint_00",a,s3d.local(root,x=-91,y=-6,z=46),kind="prismatic",axis="-X",range=(0,0.000001))
    s3d.joint("joint_buttonFront_02_joint_00",b,s3d.local(root,x=63,y=34,z=47,rx=-81.8),kind="prismatic",axis="normal",range=(0,0.000001))
    s3d.joint("joint_buttonSide_01_joint_00",c,s3d.local(root,x=94,y=0,z=89,rx=7.9),kind="prismatic",axis="normal",range=(0,4.2))
    s3d.joint("joint_buttonFront_04_joint_00",d,s3d.local(root,x=14,y=35,z=47,rx=-82.1),kind="prismatic",axis="normal",range=(0,0.000001))
    s3d.joint("joint_buttonFront_01_joint_00",e,s3d.local(root,x=73,y=34,z=47,rx=-81.8),kind="prismatic",axis="normal",range=(0,0.000001))
    s3d.joint("joint_buttonFront_03_joint_00",f,s3d.local(root,x=52,y=34,z=47,rx=-81.8),kind="prismatic",axis="normal",range=(0,0.000001))
    s3d.joint("joint_knobcup_01_joint_00",g,s3d.local(root,x=-98,y=48,z=22,rx=-82.1),kind="continuous",axis="normal")
    s3d.joint("joint_buttonSide_04_joint_00",i,s3d.local(root,x=-91,y=-11,z=89),kind="prismatic",axis="-X",range=(0,0.000001))
    s3d.joint("joint_buttonFront_06_joint_00",j,s3d.local(root,x=-14,y=35,z=47,rx=-82.1),kind="prismatic",axis="normal",range=(0,0.000001))
    s3d.joint("joint_buttonSide_03_joint_00",k,s3d.local(root,x=93,y=7,z=38,rx=7.9),kind="prismatic",axis="normal",range=(0,2.8))
    s3d.joint("joint_buttonSide_02_joint_00",l,s3d.local(root,x=93,y=5,z=52,rx=7.9),kind="prismatic",axis="normal",range=(0,2.9))
    s3d.joint("joint_buttonFront_05_joint_00",m,s3d.local(root,x=0,y=35,z=47,rx=-82.1),kind="prismatic",axis="normal",range=(0,0.000001))
    return s3d.assembly("monitor",root,a,b,c,d,e,f,g,i,j,k,l,m)


def panel_body(w=235.3,h=183,t=10,radius=24,tilt=98,face_w=220,face_h=139,face_t=7,housing_w=182,housing_h=110,housing_d=47,handle_w=180,handle_h=142,handle_t=12,bar=7,tab_w=25,tab_d=14,tab_t=2,strip_w=98,strip_h=12):
    panel=s3d.extrude("panel",s3d.rect(w=w,d=h,r=radius),h=t)
    panel=s3d.fillet(panel,r=tab_t,edges="top bottom")
    panel=s3d.at(panel,y=21.5,z=h/2,rx=tilt)
    screen=s3d.extrude("screen_border",s3d.rect(w=face_w,d=face_h,r=radius+tab_t),h=face_t)
    screen=s3d.pocket(screen,s3d.rect(w=face_w-2,d=face_h-2,r=radius+tab_t-1),depth=1.5,on=screen.face("bottom"))
    screen=s3d.at(screen,y=26,z=108,rx=tilt)
    glass=s3d.at(s3d.extrude("display",s3d.rect(w=face_w-2,d=face_h-2,r=radius+tab_t-1),h=1.5),y=25,z=108,rx=tilt)
    housing=s3d.extrude("rear_housing",s3d.rect(w=housing_w,d=housing_h,r=radius-bar+1),h=housing_d)
    housing=s3d.fillet(housing,r=2,edges="top bottom")
    housing=s3d.at(housing,y=16,z=66,rx=tilt)
    handle=s3d.extrude("carry_handle",s3d.rect(w=handle_w,d=handle_h,r=radius-bar+1),h=handle_t)
    handle=s3d.pocket(handle,s3d.rect(w=handle_w-2*bar,d=handle_h-2*bar,r=radius-2*bar+1),depth=handle_t*2,on=handle.face("top"))
    handle=s3d.at(handle,y=-3.5,z=79,rx=tilt)
    tabs=s3d.at(s3d.box("foot_tab",w=tab_w,d=tab_d,h=tab_t),on=s3d.grid(nx=2,px=115),y=-17.5,z=1,rx=tilt-90)
    stems=s3d.at(s3d.box("tab_support",w=bar,d=bar,h=bar),on=s3d.grid(nx=2,px=115),y=-17.5,z=tab_t)
    collar=s3d.at(s3d.cone("knob_mount",d=tab_w,h=bar,d2=tab_w-bar),x=-98.5,y=31,z=21,rx=-82.1)
    strip=s3d.at(s3d.extrude("control_strip",s3d.rect(w=strip_w,d=strip_h,r=2),h=bar),x=29,y=34,z=47,rx=tilt)
    panel=s3d.join(panel,screen,housing,handle,collar,strip,stems,tabs)
    s3d.material(panel,"plastic",color="#34383b")
    s3d.material(glass,"glass",color="#18262c")
    return s3d.group("panel_body_group",panel,glass)


def side_key_five(w=2,d=9,h=9):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#34383b")
    return s3d.group("side_key_five",ob)


def front_key_two(w=8,d=1,h=7):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_two",ob)


def side_key_one(w=5,d=9,h=16):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#34383b")
    return s3d.group("side_key_one",ob)


def front_key_four(w=9,d=2,h=9):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_four",ob)


def front_key_one(w=7,d=1,h=7):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_one",ob)


def front_key_three(w=7,d=1,h=7):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_three",ob)


def control_knob(w=20,d=12,h=20):
    ob=s3d.at(s3d.cone("knob",d=w,h=d,d2=w*0.8),rx=-82.1,y=-d/2,z=h/2)
    s3d.material(ob,"plastic",color="#404649")
    return s3d.group("control_knob",ob)


def side_key_four(w=2,d=8,h=9):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#34383b")
    return s3d.group("side_key_four",ob)


def front_key_six(w=9,d=2,h=9):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_six",ob)


def side_key_three(w=3,d=5,h=10):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#34383b")
    return s3d.group("side_key_three",ob)


def side_key_two(w=3,d=6,h=10):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#34383b")
    return s3d.group("side_key_two",ob)


def front_key_five(w=9,d=2,h=9):
    ob=s3d.box("key",w=w,d=d,h=h)
    s3d.material(ob,"plastic",color="#555b5e")
    return s3d.group("front_key_five",ob)
