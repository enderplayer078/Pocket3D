import sand3d as s3d


def actuator():
    base=s3d.at(mounting_plate(),x=-10,y=-8)
    housing=s3d.at(drum(),x=-10,y=-8,z=35.7)
    strands=s3d.at(looped_strands(),x=-83,y=52,z=15)
    return s3d.assembly('actuator',base,housing,strands)


def mounting_plate(h=38.5,half=172.8,hole_d=26,bore_d=28,bore_depth=12,rounding=7,a=27,b=110,c=44,e=46,f=99,g=134,i=88,j=158,k=60,l=24,m=155,n=48,o=114,p=17,q=88,r=47,t=65,u=54,v=60,y=84,z=97,shoulder=63,peak=18,ledge=95):
    p=s3d.poly([(0,y),(a,b),(c,k),(t,e),(f,e),(g,i),(j,k),(half,l),(half,-l),(m,-n),(o,-p),(q,-p),(q,-r),(t,-u),(v,-y),(l,-z),(0,-y),(-l,-z),(-v,-y),(-t,-u),(-q,-r),(-q,-p),(-o,-p),(-m,-n),(-half,-l),(-half,l),(-j,k),(-g,i),(-f,e),(-q,e),(-shoulder,u),(-shoulder,y),(-peak,ledge)],fillet=rounding)
    plate=s3d.extrude('casting',p,h=h)
    s3d.hole(plate,d=hole_d,cbore=(bore_d,bore_depth),on=s3d.grid(nx=2,px=294,on=plate.face('top')).move(y=-20))
    s3d.hole(plate,d=hole_d,cbore=(bore_d,bore_depth),on=s3d.grid(nx=2,px=266,on=plate.face('top')).move(y=53))
    s3d.material(plate,'painted_metal',color='#555b60')
    return s3d.group('mounting_plate',plate)


def drum(diameter=144,h=124.6,foot_d=155,foot_h=5,seam=67,gap=1,bevel=3,cavity_d=116,cavity_top=75.3,cavity_h=67):
    foot=s3d.cylinder('foot',d=foot_d,h=foot_h)
    lower=s3d.at(s3d.cylinder('lower',d=diameter,h=seam-foot_h),z=foot_h)
    upper=s3d.at(s3d.cylinder('cap',d=diameter,h=h-seam-gap),z=seam+gap)
    s3d.chamfer(upper,d=bevel,edges='top')
    core=s3d.at(s3d.cylinder('seam',d=diameter-gap,h=gap*3),z=seam-gap)
    solid=s3d.join(foot,lower,upper,core)
    s3d.hole(solid,d=cavity_d,depth=h-cavity_top+cavity_h,on=solid.face('top'))
    lid=s3d.at(s3d.cylinder('ceiling',d=cavity_d+gap,h=h-cavity_top),z=cavity_top)
    solid=s3d.join(solid,lid)
    s3d.material(solid,'painted_metal',color='#555b60')
    side_block_placed=s3d.at(side_block(),x=58,y=58,z=15.8)
    return s3d.group('drum',solid,side_block_placed)


def side_block(w=46,d=16,h=49,projection_d=39,projection_h=9,angle=-45,wall=3):
    block=s3d.box('junction',w=w,d=d,h=h)
    s3d.fillet(block,r=2,edges='all')
    stud=s3d.at(s3d.tube('plug',d=projection_d,d_in=projection_d-wall*2,h=projection_h),on=block.face('+Y'),y=h/2)
    solid=s3d.join(block,stud)
    s3d.hole(solid,d=projection_d-wall*2,depth=d,on=s3d.bbox(solid,'+Y').move(y=h/2))
    solid=s3d.at(solid,rz=angle)
    s3d.material(solid,'painted_metal',color='#4b5155')
    return s3d.group('side_block',solid)


def looped_strands(w=24,d=18,h=116,wire_d=2.2):
    path=s3d.spline([(0,0,0),(-w/2,0,h/5),(0,d/3,h/2),(-w/3,d/2,h),(w/2,0,h*0.92),(w/4,-d/2,h/2),(0,0,0)],closed=False)
    loop=s3d.wire('strand',path=path,d=wire_d)
    twin=s3d.transform(s3d.copy(loop),x=wire_d*2,y=wire_d*2)
    third=s3d.transform(s3d.copy(loop),x=-wire_d*2,y=-wire_d)
    tie=s3d.at(s3d.cylinder('gather',d=8,h=15),z=h/3)
    s3d.material(loop,'rubber',color='#292d30')
    s3d.material(twin,'rubber',color='#292d30')
    s3d.material(third,'rubber',color='#292d30')
    s3d.material(tie,'rubber',color='#24272a')
    return s3d.group('looped_strands',loop,twin,third,tie)
