import sand3d as s3d


def bumper():
    lip = s3d.at(lower_lip(), x=33.65, y=0, z=0)
    shelf = s3d.at(inward_shelf(), x=33.65, y=0, z=54)
    end = s3d.at(end_shell(), x=783.65, y=-129, z=38)
    twin = s3d.transform(s3d.copy(end), mirror='x', x=67.3)
    rail = s3d.at(upper_rail(), x=33.65, y=0, z=0)
    panel = s3d.at(centre_panel(), x=43, y=284, z=241)
    return s3d.assembly('bumper', lip, shelf, end, twin, rail, panel)


def lower_lip(w=1963, front=332, back=-380, band=135, h=24):
    a=w/2
    outline=s3d.poly([(-a,back),s3d.spline([(-a,back),(-a*.9,-50),(-a*.6,190),(0,front),(a*.6,190),(a*.9,-50),(a,back)]),(a-band,back),s3d.spline([(a-band,back),(a*.78,-110),(a*.48,70),(0,front-band),(-a*.48,70),(-a*.78,-110),(-a+band,back)])])
    solid=s3d.extrude('lip',outline,h=h)
    s3d.material(solid,'plastic',color='#55585a')
    return s3d.group('lower_lip',solid)


def inward_shelf(w=1810, front=227, back=-340, t=17, inner=-242, skin=10,notch_w=45,notch_d=85,pitch=300):
    a=w/2
    outline=s3d.poly([(-a,back),s3d.spline([(-a,back),(-a*.9,-50),(-a*.6,80),(0,front),(a*.6,80),(a*.9,-50),(a,back)]),(a*.85,back),s3d.spline([(a*.85,back),(a*.7,inner),(0,inner),(-a*.7,inner),(-a*.85,back)])])
    solid=s3d.extrude('shelf',outline,h=t)
    tools=s3d.at(s3d.box('notch',w=notch_w,d=notch_d,h=t*3),on=s3d.grid(nx=5,px=pitch),y=inner,z=-t)
    solid=s3d.cut(solid,tools)
    sections=[]
    for z,y in [(-32,210),(50,305),(85,260)]:
        outside=[(-a,back),(-a*.9,-30),(-a*.6,y-100),(0,y),(a*.6,y-100),(a*.9,-30),(a,back)]
        inside=[(x,yy-skin) for x,yy in reversed(outside)]
        p=s3d.poly([outside[0],s3d.spline(outside),inside[0],s3d.spline(inside)])
        sections.append(s3d.at(p,z=z))
    fascia=s3d.loft('lower_fascia',*sections)
    s3d.material(solid,'plastic',color='#55585a')
    s3d.material(fascia,'plastic',color='#55585a')
    return s3d.group('inward_shelf',solid,fascia)


def end_shell(w=463,h=590,t=10,shoulder=270,knee=179,bend=39,rear=-181):
    profiles=[]
    for z,q,neck in [(0,.5,0),(h*.48,.1,0),(h*.70,1,15),(h*.78,1,190)]:
        outside=[(-w/2+neck,shoulder-neck),(t+q*25,knee-q*30-neck/3),(w/4+q*70,bend-q*70),(w*.27+q*100,rear-q*80)]
        inside=[(x,y-t) if i<2 else (x-t,y) for i,(x,y) in enumerate(outside)]
        profiles.append(s3d.at(s3d.poly(outside+list(reversed(inside))),z=z))
    solid=s3d.loft('end_skin',*profiles)
    tips=[]
    for z,y,width in [(0,-150,140),(h*.6,-150,150),(h*.85,-250,260),(h*.95,-300,260),(h,-435,40)]:
        outside=[(w/2-35,y-width/2),(w/2-60,y+width/2)]
        inside=[(x-t,y) for x,y in reversed(outside)]
        tips.append(s3d.at(s3d.poly(outside+inside),z=z))
    tip=s3d.loft('pointed_return',*tips)
    s3d.material(solid,'plastic',color='#55585a')
    s3d.material(tip,'plastic',color='#55585a')
    return s3d.group('end_shell',solid,tip)


def upper_rail(w=1320, centre_y=171, end_y=48, centre_z=550, end_z=461, depth=70,t=40):
    sections=[]
    for x,y,z in [(-w/2,end_y,end_z),(-w/3,125,535),(0,centre_y,centre_z),(w/3,125,535),(w/2,end_y,end_z)]:
        frame=s3d.Frame(origin=(x,y,z),normal=(1,0,0),up=(0,0,1))
        profile=s3d.poly([(-depth/2,-t/2),(depth/2,-t/2),(depth/4,0),(-depth/6,t/2),(-depth/2,t/3)])
        sections.append(s3d.at(profile,on=frame))
    solid=s3d.loft('rail',*sections)
    s3d.material(solid,'plastic',color='#55585a')
    child=s3d.at(sloping_support(),x=460,y=181,z=115)
    twin=s3d.transform(s3d.copy(child),mirror='x')
    return s3d.group('upper_rail',solid,child,twin)


def sloping_support(w=208,d=65,h=374,t=24):
    solid=s3d.loft('support',s3d.station(z=0,w=t,d=d,x=-w/5,y=d/5,n=4),s3d.station(z=h*.55,w=t,d=d,x=w/4,y=-d/3,n=4),s3d.station(z=h,w=t,d=d,x=w/2,y=-d/2,n=4))
    s3d.material(solid,'plastic',color='#55585a')
    return s3d.group('sloping_support',solid)


def centre_panel(w=455,d=12,h=131):
    solid=s3d.box('panel',w=w,d=d,h=h)
    s3d.material(solid,'plastic',color='#333638')
    return s3d.group('centre_panel',solid)
