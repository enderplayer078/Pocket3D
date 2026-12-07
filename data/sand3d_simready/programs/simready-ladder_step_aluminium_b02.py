import sand3d as s3d


def stepladder():
    main = s3d.at(main_frame(), y=-40.5)
    return s3d.assembly("stepladder", main)


def main_frame(w=466, d=647, h=1433, rail_x=215, rail_w=30, rail_d=70, bottom_y=-279.5, rail_h=1390, rise=506, step_w=430, step_d=108, step_h=24, step_z=186, step_pitch=235, tray_w=464, tray_d=150, tray_h=26, wall=4):
    p = s3d.poly([(bottom_y-rail_d/2,0),(bottom_y+rail_d/2,0),(bottom_y+rise+rail_d/2,rail_h),(bottom_y+rise-rail_d/2,rail_h)])
    rail = s3d.at(s3d.extrude("rail", p, h=rail_w), x=rail_x-rail_w/2, rx=90, rz=90)
    twin = s3d.transform(s3d.copy(rail), mirror="x")
    steps=[]
    for z in (step_z, step_z+step_pitch):
        step=s3d.at(s3d.box("step", w=step_w, d=step_d, h=step_h), y=bottom_y+rise*z/rail_h+8, z=z)
        steps.append(step)
    cap=s3d.at(s3d.box("foot", w=rail_w+5, d=88, h=16), x=rail_x, y=bottom_y)
    cap2=s3d.transform(s3d.copy(cap), mirror="x")
    tray=s3d.shell(s3d.box("tray", w=tray_w, d=tray_d, h=tray_h), t=wall, open="top")
    div=s3d.at(s3d.box("divider", w=wall, d=tray_d-wall*2, h=tray_h-wall), on=s3d.grid(nx=2, px=tray_w/3), z=wall/2)
    tray=s3d.group("grip",tray,div)
    tray=s3d.at(tray,y=251,z=h-tray_h-29,rx=-20)
    support=s3d.at(support_frame(), y=253)
    shelf=s3d.at(platform(), y=78, z=609)
    root=s3d.group("main_frame",rail,twin,steps,cap,cap2,tray)
    s3d.material(root,"aluminium",color="#999da0")
    s3d.joint("joint_sm_sideladder_b02_joint_00",support,s3d.local(root,0,140,1061),kind="revolute",axis="+X",range=(-27.9,1.1))
    s3d.joint("joint_sm_shelf_b02_joint_00",shelf,s3d.local(root,0,-55,630),kind="revolute",axis="+X",range=(0,80))
    return s3d.group("main_frame_group",root,support,shelf)


def support_frame(w=485.7, d=303, h=1066, rail_x=215, rail_w=29, foot_y=107.5, rail_d=70, bar_z=120, bar_d=17, hub_d=40, hub_h=14, hub_z=621):
    outline=s3d.poly([(foot_y-rail_d/2,0),(foot_y+rail_d/2,0),(-18.5,900),s3d.spline([(-18.5,900),(-49,1000),(-90,1048),(-113.5,1066)]),(-151.5,1038),s3d.spline([(-151.5,1038),(-107,1007),(-70,947),(-58.5,907)]),(-56.5,867),(-72.5,831),(foot_y-rail_d/2,0)])
    leg=s3d.at(s3d.extrude("support_leg",outline,h=rail_w),x=rail_x-rail_w/2,rx=90,rz=90)
    twin=s3d.transform(s3d.copy(leg),mirror="x")
    foot=s3d.at(s3d.box("support_foot",w=35,d=88,h=16),x=rail_x,y=foot_y)
    foot2=s3d.transform(s3d.copy(foot),mirror="x")
    bar=s3d.at(s3d.cylinder("crossbar",d=bar_d,h=rail_x*2),x=-rail_x,y=foot_y-bar_z*0.176,z=bar_z,ry=90)
    hubs=[]
    for z in (bar_z,hub_z):
        hub=s3d.at(s3d.cylinder("pivot_boss",d=hub_d,h=hub_h),x=rail_x+rail_w/2-1,y=foot_y-z*0.176,z=z,ry=90)
        hubs.extend([hub,s3d.transform(s3d.copy(hub),mirror="x")])
    result=s3d.group("support_frame",leg,twin,foot,foot2,bar,hubs)
    s3d.material(result,"aluminium",color="#999da0")
    return result


def platform(w=402,d=379,h=43,t=4):
    deck=s3d.at(s3d.box("platform_deck",w=w,d=d,h=t),z=h-t)
    rim=s3d.shell(s3d.box("platform_skirt",w=w,d=d,h=h-t/2),t=t,open="top bottom")
    result=s3d.group("platform",deck,rim)
    s3d.material(result,"aluminium",color="#999da0")
    return result
