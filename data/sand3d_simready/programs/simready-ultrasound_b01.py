import sand3d as s3d


def workstation():
    base=s3d.at(base_01(),x=32.5,y=-39.5,z=0)
    screen=s3d.at(display_01(),x=32,y=-12.5,z=69)
    deck=s3d.at(keyboard_01(),x=32,y=133,z=17)
    s3d.joint('joint_keyboard_01_joint_00',deck,on=s3d.local(base,x=-0.5,y=45.5,z=33),kind='revolute',axis='-X',range=(-90,0))
    s3d.joint('joint_display_01_joint_00',screen,on=s3d.local(base,x=-0.5,y=23.5,z=294),kind='revolute',axis='-X',range=(-90,0))
    return s3d.assembly('workstation',base,screen,deck)


def base_01(w=379,d=111,h=352,panel_h=296,panel_d=36,r=16,wall=2,foot_h=24,slot_w=124,slot_h=34,slot_depth=30,bottom=23,angle=90):
    half=wall/2
    rear_y=-5
    arch_edge=80
    arch_shoulder=184
    panel=s3d.extrude('housing',s3d.rect(w=w,d=panel_h,r=r),h=panel_d)
    opening=s3d.extrude('opening',s3d.rect(w=w-wall*2,d=225,r=r/2),h=r-half*6)
    panel=s3d.cut(panel,s3d.at(opening,y=33.5,z=-half))
    panel=s3d.at(panel,y=30.5,z=panel_h/2,rx=angle)
    cover=s3d.extrude('rear_panel',s3d.rect(w=w,d=panel_h-bottom,r=r),h=slot_depth/2,taper=r/2)
    cover=s3d.at(cover,y=rear_y,z=(panel_h+bottom)/2,rx=angle)
    outline=s3d.poly([(-w/2,0),(w/2,0),(w/2,arch_edge),s3d.spline([(w/2,arch_edge),(w/3,arch_shoulder),(0,226),(-w/3,arch_shoulder),(-w/2,arch_edge)])])
    rear=s3d.extrude('rear_bulge',outline,h=arch_edge,taper=foot_h/2)
    rear=s3d.at(rear,y=rear_y,rx=angle)
    plan=s3d.extrude('elliptical_plan',s3d.ellipse(w=w,d=100),h=panel_h)
    rear=s3d.intersect(rear,s3d.at(plan,y=rear_y))
    rear=s3d.join(cover,rear)
    rear=s3d.cut(rear,s3d.box('lower_trim',w=w+wall,d=d+wall,h=bottom+half/2))
    rear=s3d.shell(rear,t=wall,open='bottom')
    for z in (123,167):
        tool=s3d.extrude('slot_tool',s3d.rect(w=slot_w,d=slot_h,r=-rear_y),h=slot_depth)
        rear=s3d.cut(rear,s3d.at(tool,y=-slot_depth*2,z=z,rx=-angle))
        lip=s3d.extrude('slot_lip',s3d.rect(w=slot_w+wall,d=slot_h+wall,r=-rear_y),h=slot_depth)
        lip=s3d.pocket(lip,s3d.rect(w=100,d=25,r=wall),depth=slot_depth-wall)
        rear=s3d.join(rear,s3d.at(lip,y=-slot_depth-rear_y,z=z,rx=angle))
    rear=s3d.hole(rear,d=foot_h,on=s3d.bbox(rear,'-Y').move(x=99,y=-25),depth=slot_depth)
    rear=s3d.hole(rear,d=r,on=s3d.bbox(rear,'-Y').move(x=99,y=-53),depth=slot_depth)
    foot=s3d.loft('foot',s3d.station(z=0,w=324,d=106,y=1.5,n=wall*2),s3d.station(z=foot_h,w=347,d=107,y=1.5,n=wall*2))
    panel=s3d.join(panel,foot)
    handle=s3d.extrude('handle',s3d.rect(w=w,d=h-panel_h+r,r=r),h=28)
    handle=s3d.pocket(handle,s3d.rect(w=w-40,d=h-panel_h-r,r=r/2),depth=28)
    handle=s3d.at(handle,y=bottom,z=(h+panel_h-r)/2,rx=angle)
    s3d.material(panel,'plastic',color='#b7b9b6')
    s3d.material(rear,'plastic',color='#b7b9b6')
    s3d.material(handle,'plastic',color='#747a78')
    return s3d.group('base_01',panel,rear,handle)


def display_01(w=378,d=7,h=225,r=8,border=16):
    bezel=s3d.extrude('screen_bezel',s3d.rect(w=w,d=h,r=r),h=d)
    bezel=s3d.pocket(bezel,s3d.rect(w=w-border*2,d=h-border*2,r=r/2),depth=d/2)
    glass=s3d.extrude('screen_glass',s3d.rect(w=w-border*2,d=h-border*2,r=r/2),h=d/3)
    glass=s3d.at(glass,z=d/3)
    s3d.material(bezel,'plastic',color='#4d5452')
    s3d.material(glass,'glass',color='#172b30',roughness=0.24)
    bezel=s3d.at(bezel,y=-d/2,z=h/2,rx=-90)
    glass=s3d.at(glass,y=-d/2+d/3,z=h/2,rx=-90)
    return s3d.group('display_01',bezel,glass)


def keyboard_01(w=378,d=272,h=31,r=10,skin=18):
    solid=s3d.at(s3d.extrude('deck',s3d.rect(w=w,d=d,r=r),h=skin),z=6)
    solid=s3d.fillet(solid,r=3,edges='top bottom')
    for x,y in ((118,94),(97,43),(-112,97),(-98,43),(0,88)):
        solid=s3d.hole(solid,d=38,on=solid.face('top').move(x=x,y=y),depth=3)
    support=s3d.extrude('underside_support',s3d.rect(w=243,d=75,r=r),h=7)
    solid=s3d.join(solid,s3d.at(support,y=95))
    s3d.material(solid,'plastic',color='#b7b9b6')
    parts=[solid]
    parts.append(s3d.at(function_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(number_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(upper_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(middle_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(return_key(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(lower_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(space_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(side_control_keys(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(outer_control_pads(parent=solid),x=0,y=0,z=0))
    parts.append(s3d.at(central_control_pads(parent=solid),x=0,y=0,z=0))
    sliders=(slider_01(),slider_02(),slider_03(),slider_04(),slider_05(),slider_06(),slider_07(),slider_08())
    frames=(s3d.local(solid,x=-157,y=1,z=18),s3d.local(solid,x=-153,y=-10,z=18),s3d.local(solid,x=-149,y=-20,z=18),s3d.local(solid,x=-146,y=-30,z=18),s3d.local(solid,x=-143,y=-40,z=18),s3d.local(solid,x=-139,y=-50,z=18),s3d.local(solid,x=-135,y=-60,z=18),s3d.local(solid,x=-131,y=-71,z=18))
    for i,(cap,frame) in enumerate(zip(sliders,frames),start=1):
        cap=s3d.at(cap,on=frame.offset(d=-1))
        s3d.joint('joint_slider_%02d_joint_00'%i,cap,on=frame,kind='prismatic',axis='-X',range=((-26.4,0),(-22.9,3.5),(-18.9,7.5),(-15.8,10.6),(-12.1,14.3),(-8.7,17.7),(-4.4,22),(0,26.3))[i-1])
        parts.append(cap)
    knobs=(knob_01(),knob_02(),knob_03(),knob_04(),knob_05(),knob_06(),knob_07(),knob_08(),knob_09(),knob_10(),knob_11())
    frames=(s3d.local(solid,x=104,y=-100,z=21),s3d.local(solid,x=63,y=-100,z=21),s3d.local(solid,x=22,y=-100,z=21),s3d.local(solid,x=-20,y=-100,z=21),s3d.local(solid,x=-61,y=-100,z=21),s3d.local(solid,x=-102,y=-100,z=21),s3d.local(solid,x=-142,y=-100,z=21),s3d.local(solid,x=118,y=94,z=25),s3d.local(solid,x=97,y=43,z=25),s3d.local(solid,x=-112,y=97,z=25),s3d.local(solid,x=-98,y=43,z=25))
    for i,(knob,frame) in enumerate(zip(knobs,frames),start=1):
        knob=s3d.at(knob,on=frame.offset(d=-5))
        s3d.joint('joint_knob_%02d_joint_00'%i,knob,on=frame,kind='continuous',axis='+Z')
        parts.append(knob)
    return s3d.group('keyboard_01',*parts)

def slider_01(w=10,d=6,h=4):
    return s3d.group('slider_01',slider_solid(name='slider_01',w=w,d=d,h=h))
def slider_02(w=9,d=7,h=4):
    return s3d.group('slider_02',slider_solid(name='slider_02',w=w,d=d,h=h))
def slider_03(w=9,d=7,h=4):
    return s3d.group('slider_03',slider_solid(name='slider_03',w=w,d=d,h=h))
def slider_04(w=9,d=6,h=4):
    return s3d.group('slider_04',slider_solid(name='slider_04',w=w,d=d,h=h))
def slider_05(w=9,d=6,h=4):
    return s3d.group('slider_05',slider_solid(name='slider_05',w=w,d=d,h=h))
def slider_06(w=10,d=7,h=4):
    return s3d.group('slider_06',slider_solid(name='slider_06',w=w,d=d,h=h))
def slider_07(w=10,d=7,h=4):
    return s3d.group('slider_07',slider_solid(name='slider_07',w=w,d=d,h=h))
def slider_08(w=9,d=6,h=4):
    return s3d.group('slider_08',slider_solid(name='slider_08',w=w,d=d,h=h))
def slider_solid(name,w,d,h):
    solid=s3d.extrude(name,s3d.rect(w=w,d=d,r=1),h=h)
    s3d.material(solid,'plastic',color='#4f6265')
    return solid

def knob_01(d=17,h=8):
    return s3d.group('knob_01',knob_solid(name='knob_01',d=d,h=h))
def knob_02(d=17,h=8):
    return s3d.group('knob_02',knob_solid(name='knob_02',d=d,h=h))
def knob_03(d=17,h=8):
    return s3d.group('knob_03',knob_solid(name='knob_03',d=d,h=h))
def knob_04(d=17,h=8):
    return s3d.group('knob_04',knob_solid(name='knob_04',d=d,h=h))
def knob_05(d=17,h=8):
    return s3d.group('knob_05',knob_solid(name='knob_05',d=d,h=h))
def knob_06(d=18,h=8):
    return s3d.group('knob_06',knob_solid(name='knob_06',d=d,h=h))
def knob_07(d=18,h=8):
    return s3d.group('knob_07',knob_solid(name='knob_07',d=d,h=h))
def knob_08(d=20,h=7):
    return s3d.group('knob_08',knob_solid(name='knob_08',d=d,h=h))
def knob_09(d=20,h=7):
    return s3d.group('knob_09',knob_solid(name='knob_09',d=d,h=h))
def knob_10(d=20,h=7):
    return s3d.group('knob_10',knob_solid(name='knob_10',d=d,h=h))
def knob_11(d=20,h=7):
    return s3d.group('knob_11',knob_solid(name='knob_11',d=d,h=h))
def knob_solid(name,d,h):
    solid=s3d.cylinder(name,d=d,h=h)
    s3d.material(solid,'plastic',color='#626a65')
    return solid


def function_keys(parent,w=15,d=14,h=6,pitch=15.8):
    parts=[]
    for i in range(14):
        x=157-pitch*i if i<6 else 53-pitch*(i-6) if i<10 else -16-pitch*(i-10)
        parts.append(key_on(parent=parent,index=63+i,x=x,y=56,w=w,d=d,h=h))
    return s3d.group('function_keys',*parts)


def number_keys(parent,w=15,d=16,h=6,pitch=15.8):
    parts=[]
    for i in range(13):
        parts.append(key_on(parent=parent,index=49+i,x=157-pitch*i,y=74,w=w,d=d,h=h))
    parts.append(key_on(parent=parent,index=62,x=-55,y=74,w=29,d=d,h=h))
    return s3d.group('number_keys',*parts)


def upper_keys(parent,w=15,d=15,h=6,pitch=15.8):
    parts=[key_on(parent=parent,index=36,x=153,y=90,w=23,d=d,h=h)]
    for i in range(12):
        parts.append(key_on(parent=parent,index=37+i,x=134-pitch*i,y=90,w=w,d=d,h=h))
    return s3d.group('upper_keys',*parts)


def middle_keys(parent,w=15,d=15,h=6,pitch=15.8):
    parts=[key_on(parent=parent,index=22,x=152,y=105,w=26,d=d,h=h)]
    for i in range(12):
        parts.append(key_on(parent=parent,index=23+i,x=131-pitch*i,y=105,w=w,d=d,h=h))
    return s3d.group('middle_keys',*parts)


def return_key(parent,w=22,d=31,h=6):
    return s3d.group('return_key',key_on(parent=parent,index=35,x=-59,y=98.5,w=w,d=d,h=h))


def lower_keys(parent,w=15,d=16,h=6,pitch=15.8):
    parts=[key_on(parent=parent,index=9,x=156,y=121,w=19,d=d,h=h)]
    for i in range(11):
        parts.append(key_on(parent=parent,index=10+i,x=138-pitch*i,y=121,w=w,d=d,h=h))
    parts.append(key_on(parent=parent,index=21,x=-49,y=121,w=42,d=d,h=h))
    return s3d.group('lower_keys',*parts)


def space_keys(parent,w=18,d=16,h=6):
    parts=[]
    for i,x in enumerate((156,136,117,56,-6,-24,-43,-62),start=1):
        parts.append(key_on(parent=parent,index=i,x=x,y=137,w=104 if i==4 else w,d=d,h=h))
    return s3d.group('space_keys',*parts)


def side_control_keys(parent,w=25,d=16,h=5):
    parts=[]
    for i,y in enumerate((58,81,100,119,139),start=77):
        parts.append(key_on(parent=parent,index=i,x=193,y=y,w=w,d=d,h=h))
    return s3d.group('side_control_keys',*parts)


def outer_control_pads(parent,h=5,pad_w=24,pad_d=15,tall_w=15,tall_d=34,square=18):
    parts=[]
    for i in range(2):
        x=197-22*i
        parts.append(key_on(parent=parent,index=82+i,x=x,y=171,w=tall_w,d=tall_d,h=h))
        parts.append(key_on(parent=parent,index=96-i,x=64-x,y=171,w=tall_w,d=tall_d,h=h))
        parts.append(key_on(parent=parent,index=84+i,x=194,y=215+21*i,w=pad_w,d=pad_d,h=h))
    for i in range(3):
        parts.append(key_on(parent=parent,index=86+i,x=105-8*i,y=234-26*i,w=square,d=square,h=h))
        parts.append(key_on(parent=parent,index=97+i,x=-127,y=201+20*i,w=pad_w,d=pad_d,h=h))
    parts.append(key_on(parent=parent,index=93,x=-32,y=198,w=square,d=square,h=h))
    parts.append(key_on(parent=parent,index=94,x=-36,y=245,w=30,d=square,h=h))
    for i in range(4):
        parts.append(key_on(parent=parent,index=89+i,x=73-28*i,y=158,w=pad_w,d=pad_d,h=h))
    return s3d.group('outer_control_pads',*parts)


def central_control_pads(parent,h=5):
    parts=[]
    for i,x,y,w,d in ((100,62,189,25,21),(101,32,178,31,15),(102,3,189,25,21),(103,74,222,16,38),(104,-10,222,16,38)):
        parts.append(key_on(parent=parent,index=i,x=x,y=y,w=w,d=d,h=h))
    return s3d.group('central_control_pads',*parts)

def key_on(parent,index,x,y,w,d,h):
    name='button_%02d'%index
    cap=s3d.extrude(name,s3d.rect(w=w,d=d,r=min(w,d)/4),h=h)
    s3d.material(cap,'plastic',color='#737d79' if index>76 else '#d4d5c9')
    key=s3d.at(s3d.group(name,cap),x=x-32,y=y-133,z=25)
    s3d.joint('joint_'+name+'_joint_00',key,on=s3d.local(parent,x=x-32,y=y-133,z=24),kind='prismatic',axis='+Z',range=(-2 if index in (1,3,5,6,8,10,12,14,16,17,18,20,23,24,25,26,28,30,31,32,34,35,38,40,42,44,45,47,48,50,51,53,55,56,57,58,59,61,65,66,68,69,70,71,72,75,76,77,78,80,82,84,85,87,89,90,91,92,94,95,96,98,99,100,102,103,104) else -20,0))
    return key

def slider_cap(name,w=9,d=6,h=4):
    solid=s3d.extrude(name,s3d.rect(w=w,d=d,r=1),h=h)
    s3d.material(solid,'plastic',color='#4f6265')
    return s3d.group(name,solid)

def rotary_control(name,d=17,h=8):
    solid=s3d.cylinder(name,d=d,h=h)
    s3d.material(solid,'plastic',color='#626a65')
    return s3d.group(name,solid)
