import sand3d as s3d


def bowed_latch():
    plate = s3d.at(mounting_plate(), x=-2, y=11.5, z=3)
    bow = s3d.at(front_bow(), x=-7.3, y=-14.5, z=3.5)
    boss = s3d.at(pivot_boss(), x=9, y=25, z=0)
    loop = s3d.at(upright_loop(), x=-7, y=-7, z=8)
    return s3d.assembly('bowed_latch', plate, bow, boss, loop)


def mounting_plate(cx=-2, cy=11.5, h=5, t=1, socket_d=16):
    outline=[(-39,13),(-25,30),(21,27),(32,12),(47,7),(44,-6),(16,0),(-20,-3),(-33,-7)]
    profile=s3d.poly([(x-cx,y-cy) for x,y in outline],fillet=t*3)
    sheet=s3d.at(s3d.extrude('sheet',profile,h=t),z=h-t)
    rim=s3d.extrude('rim',profile,h=h)
    rim=s3d.cut(rim,s3d.extrude('rim_inside',s3d.offset(profile,t=-t),h=h*2))
    socket=s3d.at(s3d.cylinder('socket',d=socket_d,h=h+2*t),x=-42-cx,y=6-cy,z=-t)
    sheet=s3d.join(sheet,rim,socket)
    sheet=s3d.hole(sheet,d=socket_d/3,on=[(-42-cx,6-cy),(-11-cx,18-cy),(36-cx,2-cy)])
    sheet=s3d.hole(sheet,d=socket_d-2*t,on=s3d.Frame(origin=(-42-cx,6-cy,h+t)),depth=3*t)
    rib=s3d.extrude('rib',s3d.stroke(s3d.spline([(-20-cx,-3-cy),(-25-cx,30-cy)]),t=t),h=h)
    sheet=s3d.join(sheet,rib)
    lug=s3d.cylinder('lug',d=h+2*t,h=h+2*t)
    lugs=s3d.at(lug,on=[s3d.Frame(origin=(x-cx,y-cy,0)) for x,y in [(-25,31),(33,12)]])
    s3d.material(sheet,'painted_metal',color='#777b7c')
    s3d.material(lugs,'painted_metal',color='#777b7c')
    return s3d.group('mounting_plate',sheet,lugs)


def front_bow(cx=-7.3, cy=-14.5, h=9, t=1.2, flange_z=2.5, top_z=6.5):
    outer=[(-63,-9),(-36,-22),(-7,-25),(22,-23),(49,-15)]
    inner=[(46,-8),(22,-11),(1,-10),(-5,-4),(-12,-10),(-34,-7),(-60,-5)]
    pts=[(x-cx,y-cy) for x,y in outer+inner]
    profile=s3d.poly([s3d.spline(pts[:5]),pts[5],s3d.spline(pts[5:]),pts[0]])
    wall_profile=s3d.stroke(s3d.spline([(x-cx,y-cy+t) for x,y in outer]),t=t*2.5)
    wall=s3d.extrude('outer_wall',wall_profile,h=h)
    bottom=s3d.at(s3d.extrude('lower_flange',profile,h=t),z=flange_z-t)
    top=s3d.at(s3d.extrude('upper_flange',profile,h=t),z=top_z)
    bow=s3d.join(wall,bottom,top)
    for a,b in [((-33,-5),(-34,-13)),((45,3),(43,-14))]:
        rib=s3d.extrude('end_bridge',s3d.stroke(s3d.spline([(a[0]-cx,a[1]-cy),(b[0]-cx,b[1]-cy)]),t=t*2),h=h/2)
        bow=s3d.join(bow,rib)
    s3d.material(bow,'painted_metal',color='#777b7c')
    return s3d.group('front_bow',bow)


def pivot_boss(d=16,h=19,cap_d=12,cap_h=2,bore=2):
    solid=s3d.cylinder('boss',d=d,h=h-cap_h)
    cap=s3d.at(s3d.cylinder('cap',d=cap_d,h=cap_h),z=h-cap_h)
    cap=s3d.fillet(cap,r=cap_h/3,edges='top')
    solid=s3d.join(solid,cap)
    solid=s3d.hole(solid,d=bore)
    s3d.material(solid,'brushed_steel',color='#85898a')
    barrel=s3d.at(cross_barrel(),y=-4,z=8,rx=90,rz=6)
    return s3d.group('pivot_boss',solid,barrel)


def cross_barrel(d=13,l=29,collar_d=12,collar_l=2,tip_d=8):
    solid=s3d.cylinder('barrel',d=d,h=l-collar_l*2)
    collar=s3d.at(s3d.cylinder('collar',d=collar_d,h=collar_l),z=l-collar_l*2)
    tip=s3d.at(s3d.cylinder('tip',d=tip_d,h=collar_l),z=l-collar_l)
    solid=s3d.join(solid,collar,tip)
    s3d.material(solid,'brushed_steel',color='#85898a')
    return s3d.group('cross_barrel',solid)


def upright_loop(w=18,h=32.22,wire_d=1.5,stem_h=15,oval_h=18):
    foot=s3d.box('foot',w=w/2,d=4,h=wire_d)
    stem=s3d.at(s3d.cylinder('stem',d=wire_d,h=stem_h),x=2)
    path=s3d.spline([(w/2,0,0),(0,0,oval_h/2),(-w/2,0,0),(0,0,-oval_h/2)],loop=True)
    loop=s3d.at(s3d.wire('loop',path,d=wire_d),z=h-oval_h/2-wire_d/2)
    s3d.material(foot,'brushed_steel',color='#85898a')
    s3d.material(stem,'brushed_steel',color='#85898a')
    s3d.material(loop,'brushed_steel',color='#85898a')
    return s3d.group('upright_loop',foot,stem,loop)
