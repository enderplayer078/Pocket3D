import sand3d as s3d


def wheelie_bin():
    body = s3d.at(bin_body(), y=-33, z=2)
    return s3d.assembly("wheelie_bin", body)


def bin_body(w=608, d=608, h=1130, bottom=470, wall=35, n=8, panel_w=300, panel_h=600, handle_w=360, handle_d=115, bar=25):
    lower_h = 730
    lower_w = bottom+82
    lower_y = -21
    floor = 40
    lower = s3d.loft("lower",s3d.station(z=10,w=bottom,d=bottom,y=30,n=n),s3d.station(z=lower_h,w=lower_w,d=lower_w,y=lower_y,n=n))
    upper = s3d.loft("upper",s3d.station(z=lower_h-2,w=578,d=564,y=-29,n=n),s3d.station(z=h,w=w,d=d,y=-50,n=n))
    outer = s3d.join(lower,upper)
    inside_low = s3d.loft("inside_low",s3d.station(z=floor,w=bottom-2*wall,d=bottom-2*wall,y=30,n=n),s3d.station(z=lower_h,w=lower_w-2*wall,d=lower_w-2*wall,y=lower_y,n=n))
    well = s3d.at(s3d.cylinder("wheel_well",d=panel_w,h=bottom),x=-bottom/2,y=panel_h/3-bar/2,z=floor,ry=90)
    inside_low = s3d.cut(inside_low,well)
    inside_high = s3d.loft("inside_high",s3d.station(z=lower_h-2,w=578-2*wall,d=564-2*wall,y=-29,n=n),s3d.station(z=h-bar*4,w=w-2*wall,d=d-2*wall,y=-50,n=n))
    mouth = s3d.loft("mouth",s3d.station(z=h-bar*4-2,w=w-2*wall,d=d-2*wall,y=-50,n=n),s3d.station(z=h+bar,w=w-bar/2,d=d-bar/2,y=-50,n=n))
    outer = s3d.cut(outer,inside_low,inside_high,mouth)
    outer = s3d.split(outer,s3d.local(outer,z=bar,rx=4),keep="above")
    outline = s3d.poly([(-panel_w/2,0),(panel_w/2,0),(panel_w/2,panel_h-bar*3),(panel_w/2-bar*3,panel_h),(-panel_w/2+bar*3,panel_h),(-panel_w/2,panel_h-bar*3)])
    panel = s3d.extrude("rear_panel",outline,h=12)
    panel = s3d.pocket(panel,s3d.offset(outline,t=-12))
    panel = s3d.at(panel,y=267,z=20,rx=90)
    handle = s3d.extrude("handle",s3d.rect(handle_w,handle_d,r=bar/2),h=bar)
    handle = s3d.pocket(handle,s3d.rect(handle_w-2*bar,handle_d-2*bar,r=bar/3))
    handle = s3d.at(handle,y=310,z=h+20)
    s3d.material(outer,"plastic",color="#3d5143")
    s3d.material(panel,"plastic",color="#3d5143")
    s3d.material(handle,"plastic",color="#3d5143")
    parent = s3d.group("bin_body",outer,panel,handle)
    wheels = s3d.at(wheel_set(),y=207,z=-2)
    lid_part = s3d.at(lid(),y=1,z=1077)
    s3d.joint("joint_wheels_01_joint_00",wheels,s3d.local(parent,x=-1,y=204,z=67),kind="continuous",axis="+X")
    s3d.joint("joint_lid_01_joint_00",lid_part,s3d.local(parent,x=0,y=354,z=1158),kind="revolute",axis="+X",range=(-180,0))
    return s3d.group("bin_body_group",parent,wheels,lid_part)


def wheel_set(d=137, width=57, pitch=404, axle_d=22):
    wheel = s3d.at(s3d.cylinder("wheel",d=d,h=width),x=pitch/2-width/2,z=d/2,ry=90)
    twin = s3d.transform(s3d.copy(wheel),mirror="x")
    axle = s3d.at(s3d.cylinder("axle",d=axle_d,h=pitch),x=-pitch/2,z=d/2,ry=90)
    s3d.material(wheel,"rubber",color="#292b29")
    s3d.material(twin,"rubber",color="#292b29")
    s3d.material(axle,"steel",color="#696969")
    return s3d.group("wheel_set",wheel,twin,axle)


def lid(w=664,d=664,n=7,rim_z=51,top_z=107,t=6,rib_w=132,rib_h=21,rib_pitch=238,rib_d=550,hinge_w=40,hinge_y=353):
    rim = s3d.extrude("rim",s3d.rect(w,d,r=80),h=18)
    rim = s3d.at(rim,y=-48,z=rim_z)
    rim = s3d.pocket(rim,s3d.rect(w-2*t,d-2*t,r=80-t))
    cap = s3d.loft("crown",s3d.station(z=rim_z+12,w=w-12,d=d-12,y=-48,n=n),s3d.station(z=top_z,w=w-108,d=d-80,y=-48,n=n))
    cap = s3d.shell(cap,t=t,open="start")
    cap = s3d.pocket(cap,s3d.rect(rib_w-2*t,rib_d-2*t,r=12),on=s3d.grid(nx=2,px=rib_pitch,on=cap.face("end")).move(y=-48))
    rib = s3d.extrude("broad_rib",s3d.rect(rib_w,rib_d,r=12),h=rib_h+t)
    rib = s3d.shell(rib,t=t,open="bottom")
    ribs = s3d.at(rib,on=s3d.grid(nx=2,px=rib_pitch),y=-48,z=top_z-t-3,rx=2)
    arms = s3d.at(s3d.box("hinge_arm",w=hinge_w,d=110,h=20),on=s3d.grid(nx=2,px=288),y=hinge_y-45,z=66)
    cap = s3d.join(cap,ribs,rim,arms)
    s3d.material(cap,"plastic",color="#3d5143")
    return s3d.group("lid",cap)
