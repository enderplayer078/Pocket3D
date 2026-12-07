import sand3d as s3d


def door():
    skin = s3d.at(outer_shell(), x=-93.87, y=0, z=1.5)
    inner = s3d.at(inner_stamping(), x=-79, y=0, z=40)
    return s3d.assembly('door', skin, inner)


def outer_shell(w=1407,h=621,t=4,bow=-82,ledge=74,lower=54,draft=22,inset=65):
    profile=s3d.poly([(-30,0),s3d.spline([(-30,0),(bow,260),(bow,395),(-35,560),(6,h)]),(13,h-t),(19,h-18),(ledge,h-18),(ledge,lower),(8,lower),(8,25),(-30,25)])
    volume=s3d.at(s3d.extrude('bowed_skin',profile,h=w),x=-w/2,rx=90,rz=90)
    outline=s3d.poly([(-w/2,h+lower),(w/2,h+lower),(w/2,140),s3d.spline([(w/2,140),(w/2-12,40),(w/2-60,0),(w/2-160,0)]),(-420,0),s3d.spline([(-420,0),(-530,25),(-600,110),(-w/2,h+lower)])])
    clip=s3d.at(s3d.extrude('outline',s3d.offset(outline,t=-inset),h=200,taper=-draft),y=100,rx=90)
    skin=s3d.intersect(volume,clip)
    cavity=s3d.at(s3d.extrude('inside',s3d.offset(profile,t=-t),h=w),x=-w/2,rx=90,rz=90)
    inside_clip=s3d.at(s3d.extrude('inside_outline',s3d.offset(outline,t=-inset-t),h=200,taper=-draft),y=100,rx=90)
    cavity=s3d.intersect(cavity,inside_clip)
    skin=s3d.cut(skin,cavity)
    opening=s3d.at(s3d.box('open_inner_face',w=w,d=ledge,h=h),y=ledge+ledge/2-t,z=lower+t)
    skin=s3d.cut(skin,opening)
    s3d.material(skin,kind='painted_metal',color='#55595c')
    return s3d.group('outer_shell_group',skin)


def inner_stamping(w=1298,h=574,t=4,y=74,bottom=14,corner=180,opening_top=475):
    outline=s3d.poly([(-w/2,h-t*3),(w/2-corner/3,h-t*3),(w/2,h-corner-bottom),(w/2,corner),s3d.spline([(w/2,corner),(w/2-25,y-t),(w/2-corner/2,bottom),(w/2-corner,bottom)]),(-corner*2+bottom*3,bottom),s3d.spline([(-corner*2+bottom*3,bottom),(-w/3,bottom*3),(-w/2+corner*2/3,bottom*10),(-w/2,h-t*3)])])
    solid=s3d.at(s3d.extrude('inner_sheet',outline,h=t),y=y,rx=90)
    opening=s3d.poly([(-w/2+corner/2,y+20),(-corner/6,y+20),(-w/10,h/2),(-corner-t*10,h-corner+bottom),(-corner-bottom,opening_top),(-w/2+y,opening_top)],fillet=20)
    tool=s3d.at(s3d.extrude('sweeping_opening',opening,h=y),y=y+t,rx=90)
    solid=s3d.cut(solid,tool)
    window=s3d.at(s3d.extrude('window',s3d.rect(w=corner+bottom*3,d=y+t),h=y),x=corner/2,y=y+t,z=h-corner-corner/4,rx=90)
    solid=s3d.cut(solid,window)
    bulge=s3d.at(s3d.extrude('bulge_opening',s3d.ellipse(w=corner+bottom*2,d=h/2-corner/4),h=y),x=388,y=y+t,z=h/2-corner/4,rx=90)
    solid=s3d.cut(solid,bulge)
    border=s3d.extrude('stepped_border',outline,h=22)
    bore=s3d.at(s3d.extrude('border_inside',s3d.offset(outline,t=-25),h=y),z=-t)
    border=s3d.cut(border,bore)
    border=s3d.at(border,y=y+20,rx=90)
    landing=s3d.at(s3d.box('bridge_landing',w=corner,d=t,h=bottom*2),x=-corner*2,y=y-t/2,z=opening_top-bottom)
    s3d.material(solid,kind='painted_metal',color='#55595c')
    s3d.material(border,kind='painted_metal',color='#55595c')
    s3d.material(landing,kind='painted_metal',color='#55595c')
    upper_bridge_placed=s3d.at(upper_bridge(),x=-62,y=88,z=475.5)
    central_bridge_placed=s3d.at(central_bridge(),x=64,y=80,z=107)
    end_brace_placed=s3d.at(end_brace(),x=388,y=80,z=145)
    upper_mount_placed=s3d.at(upper_mount(),x=498,y=69,z=520.5)
    return s3d.group('inner_stamping_group',solid,border,landing,upper_bridge_placed,central_bridge_placed,end_brace_placed,upper_mount_placed)


def upper_bridge(w=1035,d=26,h=57,t=4):
    solid=s3d.box('bridge',w=w,d=d,h=h)
    solid=s3d.shell(solid,t=t,open='bottom -Y')
    ledge=s3d.poly([(-399,-15),(-359,-60),(-244,-68),(-224,-15)])
    press=s3d.extrude('broad_bridge',ledge,h=d)
    press=s3d.shell(press,t=t,open='top')
    press=s3d.at(press,y=10,rx=90)
    diagonal=s3d.poly([(-160,-61),(-67,-137),(-33,-93),(-122,-19)])
    brace=s3d.extrude('diagonal_bridge',diagonal,h=d)
    brace=s3d.shell(brace,t=t,open='top')
    brace=s3d.at(brace,y=10,rx=90)
    s3d.material(solid,kind='painted_metal',color='#55595c')
    s3d.material(press,kind='painted_metal',color='#55595c')
    s3d.material(brace,kind='painted_metal',color='#55595c')
    return s3d.group('upper_bridge_group',solid,press,brace)


def central_bridge(w=162,d=24,h=198,t=4,window_w=230,window_h=78,window_depth=56):
    solid=s3d.extrude('central_plate',s3d.rect(w=w,d=h,r=20),h=d)
    solid=s3d.shell(solid,t=t,open='top')
    solid=s3d.at(solid,y=14,z=h/2,rx=90)
    s3d.hole(solid,d=43,on=solid.face('+Y').move(x=-10,y=158))
    s3d.hole(solid,d=43,on=solid.face('+Y').move(x=32,y=59))
    recess=s3d.box('upper_window',w=window_w,d=window_depth,h=window_h)
    recess=s3d.shell(recess,t=t,open='+Y')
    recess=s3d.at(recess,x=26,y=-34,z=201)
    s3d.material(solid,kind='painted_metal',color='#55595c')
    s3d.material(recess,kind='painted_metal',color='#55595c')
    return s3d.group('central_bridge_group',solid,recess)


def end_brace(w=245,d=28,h=290,t=4,round_d=170):
    outline=s3d.poly([(-w/2+8,h-47),(-w/2+42,65),s3d.spline([(-w/2+42,65),(-58,23),(0,4),(65,19),(109,70),(114,115),(95,160)]),(-60,h),(-w/2+8,h-47)])
    solid=s3d.extrude('raised_teardrop',outline,h=d)
    solid=s3d.shell(solid,t=t,open='top')
    solid=s3d.hole(solid,d=round_d,on=(11,105))
    solid=s3d.at(solid,y=d-10,rx=90)
    s3d.material(solid,kind='painted_metal',color='#55595c')
    return s3d.group('end_brace_group',solid)


def upper_mount(w=139,d=46,h=137,t=5):
    outline=s3d.poly([(-w/2,0),(w/2,0),(-w/2+16,h)])
    solid=s3d.at(s3d.extrude('mount',outline,h=t),y=t/2,rx=90)
    flange=s3d.at(s3d.box('mount_flange',w=t,d=d,h=h-35),x=-w/2+16,y=0,z=35)
    s3d.material(solid,kind='painted_metal',color='#55595c')
    s3d.material(flange,kind='painted_metal',color='#55595c')
    return s3d.group('upper_mount_group',solid,flange)
