import sand3d as s3d


def warehouse_rack():
    rack = s3d.at(shelf_stack(), z=540)
    return s3d.assembly('warehouse_rack', rack)


def shelf_stack(w=3100, d=1208, pitch=600, rail_h=80, t=10):
    solids=[]
    for level in range(4):
        z=level*pitch
        deck=s3d.at(s3d.box('deck', w=w-110, d=d-100, h=t), z=z+rail_h)
        rails=s3d.at(s3d.box('edge_rail', w=w, d=45, h=rail_h), on=s3d.grid(nx=1, ny=2, py=1150), z=z)
        s3d.material(deck, 'steel', color='#777d80')
        s3d.material(rails, 'steel', color='#777d80')
        solids.extend([deck,rails])
    frame=s3d.at(end_frame(), x=-1525, z=-540)
    twin=s3d.transform(s3d.copy(frame), mirror='x')
    bottom=s3d.at(bottom_cargo(), z=90)
    second=s3d.at(second_cargo(), z=690)
    third=s3d.at(third_cargo(), z=1290)
    top=s3d.at(top_cargo(), z=1890)
    return s3d.group('shelf_stack', *solids, frame,twin,bottom,second,third,top)


def end_frame(w=50,d=1150,h=2500,t=4, cross=24, low=88, high=2439):
    post=s3d.extrude('angle_post', s3d.poly([(-w/2,-w/2),(w/2,-w/2),(w/2,-w/2+t),(-w/2+t,-w/2+t),(-w/2+t,w/2),(-w/2,w/2)]), h=h)
    a=s3d.at(post,y=-d/2)
    b=s3d.transform(s3d.copy(a), mirror='y')
    bars=[]
    for z in (low,(low+high)/2,high):
        bars.append(s3d.at(s3d.box('crossbar',w=cross,d=d,h=cross),z=z-cross/2))
    brace=s3d.wire('diagonal', path=[(0,-d/2,low),(0,d/2,(low+high)/2)], d=cross)
    ob=s3d.group('end_frame',a,b,*bars,brace)
    s3d.material(ob,'steel',color='#777d80')
    return ob


def bottom_cargo():
    obs=[]
    for w,d,h,x,y in [(377,546,370,-1244,231),(538,536,406,-762,306),(402,482,320,389,339),(327,474,322,838,335),(498,496,376,-418,-318),(538,536,406,128,-284),(498,496,376,674,-228),(441,586,302,1179,-222)]:
        obs.append(s3d.at(carton(w=w,d=d,h=h),x=x,y=y))
    return s3d.group('bottom_cargo',*obs)


def second_cargo():
    obs=[]
    for w,d,h,x,y in [(353,359,358,-1294,-262),(399,397,300,-896,-232),(441,586,302,-433,-249),(377,546,374,-14,-279),(399,397,300,385,-232),(447,608,440,837,-270),(399,397,400,1258,-171),(377,455,228,1287,289),(327,319,322,897,293),(377,546,374,544,319),(399,397,374,157,337),(399,401,400,-255,266),(327,394,194,-653,254),(260,397,260,-963,334),(377,455,300,-1291,214)]:
        obs.append(s3d.at(carton(w=w,d=d,h=h),x=x,y=y))
    return s3d.group('second_cargo',*obs)


def third_cargo():
    obs=[]
    for w,d,h,x,y in [(447,608,440,-1235,-263),(399,397,300,-763,-246),(402,482,320,193,-215),(441,608,302,665,-270),(399,397,300,1125,-171),(306,308,306,-1299,221),(260,397,200,-986,382),(377,546,374,-655,302),(314,319,318,-283,436),(327,474,322,63,335),(402,482,320,492,346),(377,546,374,908,303),(353,359,358,1298,389)]:
        obs.append(s3d.at(carton(w=w,d=d,h=h),x=x,y=y))
    return s3d.group('third_cargo',*obs)


def top_cargo():
    obs=[]
    for w,d,h,x,y in [(402,482,320,-1202,319),(314,319,318,-788,436),(399,397,304,845,350),(353,359,360,1298,389),(327,474,324,743,-338),(402,482,320,1168,-331)]:
        obs.append(s3d.at(carton(w=w,d=d,h=h),x=x,y=y))
    return s3d.group('top_cargo',*obs)


def carton(w=402,d=482,h=320):
    ob=s3d.box('carton',w=w,d=d,h=h)
    s3d.material(ob,'plastic',color='#a58b65')
    return ob