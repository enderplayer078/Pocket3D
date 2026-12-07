import sand3d as s3d


def tray_rack():
    frame = s3d.at(rack_frame(), z=2)
    bottom = s3d.at(bottom_trays(), y=10, z=623)
    lower = s3d.at(lower_middle_trays(), y=-20, z=1223)
    upper = s3d.at(upper_middle_trays(), y=-20, z=1823)
    top = s3d.at(top_trays(), y=10, z=2423)
    return s3d.assembly('tray_rack', frame, bottom, lower, upper, top)


def rack_frame(w=3100, d=607, h=2484, post=48, t=16, shelf_z=540, pitch=600, rail_h=82, brace=24):
    parts = []
    angle = s3d.poly([(-post/2,-post/2),(post/2,-post/2),(post/2,-post/2+t/2),(-post/2+t/2,-post/2+t/2),(-post/2+t/2,post/2),(-post/2,post/2)])
    for y in (-d/2+post/2,d/2-post/2):
        p = s3d.at(s3d.extrude('corner_post', angle, h=h), x=-w/2+post/2,y=y)
        parts.extend([p,s3d.transform(s3d.copy(p),mirror='x')])
    for i in range(4):
        z = shelf_z+i*pitch
        parts.append(s3d.at(s3d.box('shelf',w=w,d=d,h=t/2),z=z+rail_h-t/2))
        for y in (-d/2+post/2,d/2-post/2):
            parts.append(s3d.at(s3d.box('shelf_rail',w=w,d=post,h=rail_h),y=y,z=z))
    for z in (rail_h, pitch*2+rail_h/2, h-post):
        p = s3d.at(s3d.box('end_crossbar',w=brace,d=d-post,h=brace),x=-w/2+post/2,z=z)
        parts.extend([p,s3d.transform(s3d.copy(p),mirror='x')])
    p = s3d.at(s3d.wire('end_diagonal',[(0,-d/2+post/2,rail_h),(0,d/2-post/2,pitch*2)],d=brace),x=-w/2+post/2)
    parts.extend([p,s3d.transform(s3d.copy(p),mirror='x')])
    for p in parts:
        s3d.material(p,'painted_metal',color='#626b6e')
    return s3d.group('rack_frame',parts)


def bottom_trays(w=615,d=500,h=310,t=8,pitch=750,shift=25):
    solids=[]
    for i,kind in enumerate(('slope','stack','sheets','stack')):
        solids.append(s3d.at(storage_tray(w=w,d=d,h=h,t=t,kind=kind),x=(i-1.5)*pitch+shift))
    return s3d.group('bottom_trays',solids)


def storage_tray(w,d,h,t,kind):
    base=s3d.box('tray_floor',w=w,d=d,h=t)
    back=s3d.at(s3d.box('tray_back',w=w,d=t,h=h),y=(d-t)/2)
    front=s3d.at(s3d.box('tray_front',w=w,d=t,h=h/2),y=-(d-t)/2)
    profile=s3d.poly([(-d/2,0),(d/2,0),(d/2,h),(-d/4,h),(-d/2,h/2)])
    side=s3d.at(s3d.extrude('tray_side',profile,h=t),x=-w/2,rx=90,rz=90)
    twin=s3d.transform(s3d.copy(side),mirror='x')
    tray=s3d.join(base,back,front,side,twin)
    s3d.material(tray,'painted_metal',color='#858781')
    items=[]
    if kind=='sheets':
        sheet=s3d.box('upright_sheet',w=t*3,d=d/2+t*6,h=h)
        sheet=s3d.at(sheet,on=s3d.grid(12,px=(w-t*6)/12),z=t,y=d/4-t*5)
        items.append(sheet)
    elif kind=='stack':
        for i in range(4):
            slab=s3d.box('flat_stack',w=w/2-t*5,d=d-t*8,h=t*3)
            slab=s3d.at(slab,on=s3d.grid(2,px=w/2),z=t+i*h/4.5)
            items.append(slab)
    else:
        for x in (-w/4,w/4):
            divider=s3d.at(s3d.wedge('sloping_divider',w=w/2-t*5,d=d-t*6,h=h-t*4,top=w/6),x=x,z=t)
            items.append(divider)
    for item in items:
        s3d.material(item,'aluminium',color='#9b9e9b')
    return s3d.merge(tray,items)


def lower_middle_trays(w=615,d=500,h=300,t=8,pitch=750,shift=25):
    solids=[]
    for i,kind in enumerate(('stack','stack','slope','sheets')):
        solids.append(s3d.at(storage_tray(w=w,d=d,h=h,t=t,kind=kind),x=(i-1.5)*pitch+shift))
    return s3d.group('lower_middle_trays',solids)


def upper_middle_trays(w=615,d=500,h=300,t=8,pitch=750,shift=45):
    solids=[]
    for i,kind in enumerate(('stack','stack','sheets','slope')):
        solids.append(s3d.at(storage_tray(w=w,d=d,h=h,t=t,kind=kind),x=(i-1.5)*pitch+shift))
    return s3d.group('upper_middle_trays',solids)


def top_trays(w=615,d=520,h=300,t=8,pitch=750,shift=45):
    solids=[]
    for i,kind in enumerate(('stack','sheets','stack','slope')):
        solids.append(s3d.at(storage_tray(w=w,d=d,h=h,t=t,kind=kind),x=(i-1.5)*pitch+shift))
    return s3d.group('top_trays',solids)
