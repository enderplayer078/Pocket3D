import sand3d as s3d


def controller():
    base = s3d.at(case(), x=8.4, y=-1.4, z=3.5)
    return s3d.assembly('controller', base)


def case(w=86.3, d=176.8, h=33.5, waist=4, corner=14, bevel=9, panel_w=64, panel_d=40, panel_y=-54, dial_d=45, dial_y=11.4, socket_y=64, pitch=20.5):
    a=w/2
    b=d/2
    outline=s3d.spline([(0,-b),(a*0.8,-b+3),(a,-b+corner),(a-2,-b/2),(a-waist,0),(a-2,b/2),(a,b-corner),(a*0.8,b-3),(0,b),(-a*0.8,b-3),(-a,b-corner),(-a+2,b/2),(-a+waist,0),(-a+2,-b/2),(-a,-b+corner),(-a*0.8,-b+3)],closed=True)
    body = s3d.at(s3d.extrude('housing', outline, h=h),x=1)
    s3d.chamfer(body, d=bevel, edges='bottom')
    s3d.fillet(body, r=6, edges='top')
    s3d.pocket(body, s3d.rect(w=panel_w,d=panel_d,r=1), depth=4, on=body.face('top').move(y=panel_y))
    s3d.hole(body, d=dial_d, depth=6, on=body.face('top').move(x=0.6,y=dial_y))
    sockets=s3d.grid(nx=3,px=pitch,on=body.face('top').move(x=0.6,y=socket_y))
    s3d.hole(body, d=5, depth=9, cbore=(9,3), on=sockets)
    lips=s3d.at(s3d.tube('socket_lips',d=11,d_in=9,h=1),on=sockets,z=-0.5)
    s3d.join(body,lips)
    s3d.material(body, kind='plastic', color='#34383c')
    display = s3d.at(panel(), x=0.6, y=panel_y, z=h-4.5)
    dial = s3d.at(circular_control(), x=1.6, y=dial_y, z=h-5)
    knob = s3d.at(round_projection(), x=-28.4, y=-22.6, z=h-2)
    return s3d.group('case', body, display, dial, knob)


def panel(w=62,d=38,h=3, border=2, bar_w=13, bar_d=5, pitch=16):
    rim = s3d.extrude('panel_border',s3d.rect(w=w,d=d,r=1),h=h)
    s3d.pocket(rim,s3d.rect(w=w-border*2,d=d-border*2,r=border/2),depth=h/2,on=rim.face('top'))
    s3d.material(rim,kind='plastic',color='#202428')
    glass = s3d.at(s3d.box('screen',w=w-border*4,d=d-border*4,h=h/2),z=h/3)
    s3d.material(glass,kind='glass',color='#69766b')
    bars = s3d.at(s3d.extrude('keys',s3d.rect(w=bar_w,d=bar_d,r=1),h=h),on=s3d.grid(nx=3,px=pitch),x=border*3,y=d/2+bar_d,z=h/2)
    s3d.material(bars,kind='rubber',color='#55595b')
    return s3d.group('panel',rim,glass,bars)


def circular_control(d=43,h=2,grip_w=12,grip_h=10,angle=25):
    disk = s3d.cylinder('selector',d=d,h=h)
    s3d.fillet(disk,r=h/2,edges='top')
    grip = s3d.at(s3d.extrude('grip',s3d.slot(l=d-2,d=grip_w),h=grip_h),z=h-1,rz=90+angle)
    s3d.fillet(grip,r=2,edges='top')
    s3d.join(disk,grip)
    s3d.material(disk,kind='plastic',color='#424649')
    return s3d.group('circular_control',disk)


def round_projection(d=18,h=8):
    knob = s3d.cylinder('knob',d=d,h=h)
    s3d.fillet(knob,r=1,edges='top')
    s3d.material(knob,kind='rubber',color='#45494b')
    return s3d.group('round_projection',knob)
