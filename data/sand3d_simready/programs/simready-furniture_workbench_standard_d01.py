import sand3d as s3d


def workbench():
    base = s3d.at(body_01(), x=-78, y=54, z=0)
    tray = s3d.at(shelf_02(), x=-373, y=62.5, z=744)
    s3d.joint('joint_shelf_02_joint_00', tray, on=s3d.local(base, x=-295, y=303, z=775), kind='prismatic', axis='+Y', range=(-6.5,493.5))
    other = s3d.at(shelf_01(), x=217, y=60.5, z=744)
    s3d.joint('joint_shelf_01_joint_00', other, on=s3d.local(base, x=295, y=301, z=775), kind='prismatic', axis='+Y', range=(-4.4,495.6))
    return s3d.assembly('workbench', base, tray, other)


def body_01(w=1220, d=620, h=1560, post=36, px=1170, py=570, front_h=870, low=110, middle=487, top=870, skirt=55, t=2, cap_d=300, cap_z=1530, panel_low=870, panel_y=-278, strip=24, foot=46, foot_h=10):
    solids=[]
    for x in (-px/2, px/2):
        for y in (-py/2, py/2):
            leg=s3d.at(s3d.box('upright',post,post,h if y<0 else front_h),x=x,y=y)
            solids.append(leg)
            solids.append(s3d.at(s3d.box('foot',foot,foot,foot_h),x=x,y=y))
    for level in (low,middle,top):
        sheet=s3d.at(s3d.box('shelf',w-post/2,d-post/2,t),z=level-t)
        solids.append(sheet)
        for y in (-py/2,py/2):
            solids.append(s3d.at(s3d.box('shelf_rail',w-post/2,t,skirt),y=y,z=level-skirt))
        for x in (-px/2,px/2):
            solids.append(s3d.at(s3d.box('end_rail',t,py,skirt),x=x,z=level-skirt))
    solids.append(s3d.at(s3d.box('back_panel',w-post,t,h-panel_low-post),y=panel_y,z=panel_low))
    for x in (-w/2+post/2,-w/6,w/6,w/2-post/2):
        solids.append(s3d.at(s3d.box('panel_strip',strip,post/2,h-panel_low),x=x,y=panel_y,z=panel_low))
    for z in (panel_low,h-post):
        solids.append(s3d.at(s3d.box('panel_rail',w,post,post),y=-py/2,z=z))
    solids.append(s3d.at(s3d.box('cap_shelf',w,cap_d,t),y=-py/2+cap_d/2-post/2,z=cap_z))
    for x in (-w/2+t/2,w/2-t/2):
        solids.append(s3d.at(s3d.box('cap_end',t,cap_d,h-cap_z),x=x,y=-py/2+cap_d/2-post/2,z=cap_z))
    solids.append(s3d.at(s3d.box('cap_lip',w,t,h-cap_z),y=-py/2+cap_d-post/2,z=cap_z))
    result=s3d.group('body_01',solids)
    s3d.material(result,kind='painted_metal',color='#737779')
    return result


def shelf_02(w=544,d=595,h=61,t=2,rail=16):
    floor=s3d.box('tray_floor',w,d,t)
    front=s3d.at(s3d.box('tray_front',w,t,h),y=d/2-t/2)
    back=s3d.at(s3d.box('tray_back',w,t,h),y=-d/2+t/2)
    side=s3d.at(s3d.box('tray_side',t,d,h),x=-w/2+rail)
    twin=s3d.transform(s3d.copy(side),mirror='x')
    result=s3d.group('shelf_02',floor,front,back,side,twin)
    s3d.material(result,kind='painted_metal',color='#737779')
    return result


def shelf_01(w=544,d=595,h=61,t=2,rail=16):
    floor=s3d.box('tray_floor',w,d,t)
    front=s3d.at(s3d.box('tray_front',w,t,h),y=d/2-t/2)
    back=s3d.at(s3d.box('tray_back',w,t,h),y=-d/2+t/2)
    side=s3d.at(s3d.box('tray_side',t,d,h),x=-w/2+rail)
    twin=s3d.transform(s3d.copy(side),mirror='x')
    result=s3d.group('shelf_01',floor,front,back,side,twin)
    s3d.material(result,kind='painted_metal',color='#737779')
    return result