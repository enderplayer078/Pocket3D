import sand3d as s3d


def power_strip():
    root = s3d.at(outlet_01(), x=0, y=0, z=0)
    button = s3d.at(button_01(), x=-58.5, y=0, z=41)
    s3d.joint('joint_button_01_joint_00', button, s3d.local(root, x=-58, y=0, z=43), kind='revolute', axis='+Y', range=(-12.5, 8.0))
    return s3d.assembly('power_strip', root, button)


def outlet_01(w=224, d=137, bottom=6, top=42, edge_top=36, edge_bottom=10, shoulder_x=115, shoulder_w=37, shoulder_d=160, plate=7, height=46, notch=32, pad_w=30, pad_d=29, pad_y=39, pad_h=3, pitch=35, start=-59, rail_d=6, rail_y=75, rail_z=27, tab_y=-83, tab_x=-107, hole_d=10, plug_x=-155, plug_y=-76, gap=14):
    profile = s3d.poly([(-d/2,edge_bottom),(-d/2,edge_top),(0,top),(d/2,edge_top),(d/2,edge_bottom),(0,bottom)])
    case = s3d.at(s3d.extrude('case',profile,h=w),rx=90,rz=90,x=-w/2)
    solids = []
    rib_profile = s3d.poly([(-d/2,bottom),(-d/2,height-bottom),(0,height),(d/2,height-bottom),(d/2,bottom),(0,0)])
    rib = s3d.at(s3d.extrude('end_rib',rib_profile,h=w/2-(shoulder_x-shoulder_w/2)),rx=90,rz=90,x=shoulder_x-shoulder_w/2)
    solids.extend([rib,s3d.transform(s3d.copy(rib),mirror='x')])
    end_profile = s3d.poly([(-shoulder_d/2,height-bottom),(0,height+2),(shoulder_d/2,height-bottom),(shoulder_d/2,height-bottom-plate),(0,height+2-plate),(-shoulder_d/2,height-bottom-plate)])
    end = s3d.at(s3d.extrude('shoulder',end_profile,h=shoulder_w),rx=90,rz=90,x=shoulder_x-shoulder_w/2)
    end = s3d.intersect(end,s3d.at(s3d.extrude('round_plan',s3d.rect(shoulder_w,shoulder_d,r=hole_d),h=height*2),x=shoulder_x))
    notch_tool = s3d.extrude('cutback',s3d.poly([(w/2,-notch/2),(w/2,notch/2),(shoulder_x+shoulder_w,notch),(shoulder_x+shoulder_w,-notch)]),h=height*2)
    end = s3d.cut(end,notch_tool)
    lower = s3d.transform(s3d.copy(end),mirror='z',z=height)
    solids.extend([end,lower,s3d.transform(s3d.copy(end),mirror='x'),s3d.transform(s3d.copy(lower),mirror='x')])
    for y in (-height,height):
        web = s3d.at(s3d.box('end_web',shoulder_w-plate,shoulder_d/2-notch,height-plate),x=shoulder_x-plate/2,y=y,z=plate/2)
        solids.extend([web,s3d.transform(s3d.copy(web),mirror='x')])
    for y in (-pad_y,pad_y):
        for x in (start,start+pitch+gap,start+pitch*2+gap,start+pitch*3+gap):
            pad = s3d.at(s3d.box('socket_pad',pad_w,pad_d,pad_h),x=x,y=y,z=top-pad_h)
            for dx in (-pad_w/5,pad_w/5):
                frame = s3d.local(pad,x=dx,y=-y/pad_y*pad_d/6,z=pad_h)
                case = s3d.pocket(case,s3d.rect(pad_h,pad_d/3),depth=pad_h*3,on=frame)
                pad = s3d.pocket(pad,s3d.rect(pad_h,pad_d/3),depth=pad_h*3,on=frame)
            frame = s3d.local(pad,y=y/pad_y*pad_d/4,z=pad_h)
            case = s3d.hole(case,d=hole_d-pad_h,depth=pad_h*3,on=frame)
            pad = s3d.hole(pad,d=hole_d-pad_h,depth=pad_h*3,on=frame)
            solids.append(pad)
    strip = s3d.at(s3d.box('central_strip',w-shoulder_w*2,notch*2/3,pad_h),z=top-pad_h/3)
    solids.append(strip)
    rail = s3d.at(s3d.wire('edge_rail',path=s3d.rect(w=shoulder_x*2+shoulder_w-rail_d*2,d=rail_y*2,r=hole_d),d=rail_d),z=rail_z)
    solids.append(rail)
    strand = s3d.wire('lower_rail',path=[(-shoulder_x-shoulder_w/3,0,rail_z-rail_d),(-shoulder_x-shoulder_w/3,-rail_y,rail_z-rail_d),(shoulder_x+shoulder_w/3,-rail_y,rail_z-rail_d),(shoulder_x+shoulder_w/3,0,rail_z-rail_d)],d=rail_d,fillet=hole_d)
    solids.append(strand)
    for z in (plate/2,height-plate):
        tab = s3d.at(s3d.extrude('mount_tab',s3d.rect(shoulder_w,notch/2,r=rail_d),h=plate),x=tab_x,y=tab_y,z=z)
        tab = s3d.hole(tab,d=hole_d,on=s3d.local(tab,z=plate))
        solids.append(tab)
    plug = s3d.at(s3d.extrude('end_connector',s3d.rect(shoulder_w,notch/2,r=pad_h),h=notch/2),x=plug_x,y=plug_y,z=rail_z-plate)
    neck = s3d.at(s3d.box('connector_neck',shoulder_w,rail_d,plate),x=(plug_x-tab_x)/2+tab_x,y=plug_y,z=rail_z)
    solids.extend([plug,neck])
    housing = s3d.join(case,solids)
    result = s3d.group('outlet_01',housing)
    s3d.material(result,kind='plastic',color='#363a40')
    return result


def button_01(w=31,d=12,h=8):
    rocker = s3d.extrude('rocker',s3d.poly([(-w/2,0),(w/2,0),(w/2,h/3),(-w/2,h)]),h=d)
    rocker = s3d.at(rocker,rx=90,y=d/2)
    s3d.material(rocker,kind='plastic',color='#b51e2d')
    return s3d.group('button_01',rocker)
