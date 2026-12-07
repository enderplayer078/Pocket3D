import sand3d as s3d


def bucket():
    root = s3d.at(bucket_body(), z=0)
    return s3d.assembly('bucket', root)


def bucket_body(base_d=210, shoulder_d=229, shoulder_z=196, band_d=260, band_bottom=204, band_top=243, rim_d=250, rim_top=248, recess_d=207, disk_z=218, skirt_bottom=171, skirt_t=3, rib_d=2, tab_w=12, tab_d=19, tab_h=5, body_top=199, underside=216, neck_d=245, pad_w=20,pad_h=18,skirt_step=185):
    core = s3d.revolve('body', s3d.poly([(0,0),(base_d/2,0),(shoulder_d/2,shoulder_z-1),(neck_d/2,shoulder_z-1),(neck_d/2,body_top),(neck_d/2-skirt_t,body_top),(neck_d/2-skirt_t,shoulder_z),(shoulder_d/2-skirt_t,shoulder_z),(base_d/2-skirt_t,skirt_t),(0,skirt_t)]))
    lid = s3d.revolve('lid', s3d.poly([(0,underside),(neck_d/2,underside),(neck_d/2,body_top-1),(neck_d/2+skirt_t,body_top-1),(neck_d/2+skirt_t,band_bottom),(band_d/2,band_bottom),(band_d/2,band_top),(rim_d/2,band_top),(rim_d/2,rim_top),(rim_d/2-8,rim_top),(rim_d/2-8,rim_top-11),(recess_d/2,rim_top-11),(recess_d/2,disk_z),(0,disk_z)]))
    skirt = s3d.at(s3d.tube('skirt', d=band_d-2, d_in=band_d-2-skirt_t*2, h=shoulder_z-skirt_step+1), z=skirt_step)
    lobe=s3d.revolve('skirt_lobe',s3d.poly([(band_d/2-1-skirt_t,skirt_bottom),(band_d/2-1,skirt_bottom),(band_d/2-1,skirt_step+1),(band_d/2-1-skirt_t,skirt_step+1)]),angle=40)
    lobes=s3d.at(lobe,on=s3d.ring(n=4,r=0,start=-20))
    rib=s3d.cylinder('rib',d=rib_d,h=band_top-band_bottom)
    ribs=[]
    for angle in range(0,360,90):
        ribs.extend(s3d.at(s3d.copy(rib),on=s3d.ring(n=10,r=band_d/2,start=angle,angle=28),z=band_bottom))
    s3d.delete(rib)
    tabs = s3d.at(s3d.box('tab', w=tab_w,d=tab_d,h=tab_h),on=s3d.ring(n=4,r=recess_d/2+tab_d/2,start=45),z=rim_top-tab_h)
    pads=s3d.at(s3d.box('pad',w=skirt_t*2,d=pad_w,h=pad_h),on=s3d.ring(n=2,r=band_d/2-skirt_t,start=0),z=skirt_bottom)
    s3d.join(core,lid,skirt,lobes,ribs,tabs,pads)
    s3d.material(core,'plastic',color='#343b40')
    root = s3d.group('bucket_body',core)
    handle = s3d.at(swing_handle(),z=67)
    lock = s3d.at(rim_lock(),x=-107.5,y=28,z=238)
    s3d.joint('joint_sm_handle_a01_joint_00',handle,on=s3d.local(root,x=0,y=0,z=183),kind='revolute',axis='+X',range=(-260,0))
    s3d.joint('joint_sm_lock_a01_joint_00',lock,on=s3d.local(root,x=-112,y=8,z=242),kind='revolute',axis='+Z',range=(0,3))
    return s3d.group('bucket_body_group',root,handle,lock)


def swing_handle(end_x=126,bulge_x=134,bend_y=-85,bottom_y=-160,strip=3.5,depth=16,tilt=42,pivot_h=116,grip_w=62,grip_d=6):
    path=s3d.spline([(end_x,0),(bulge_x,-40),(bulge_x,bend_y),(124,-122),(103,-145),(70,bottom_y),(31,bottom_y),(-31,bottom_y),(-70,bottom_y),(-103,-145),(-124,-122),(-bulge_x,bend_y),(-bulge_x,-40),(-end_x,0)])
    bail=s3d.extrude('bail',s3d.stroke(path,t=strip),h=depth,both=True)
    bail=s3d.at(bail,rx=tilt,z=pivot_h)
    grip=s3d.box('grip',w=grip_w,d=grip_d,h=depth)
    grip=s3d.at(grip,y=bottom_y,z=-depth/2)
    grip=s3d.transform(grip,rx=tilt,z=pivot_h)
    s3d.join(bail,grip)
    s3d.material(bail,'plastic',color='#343b40')
    return s3d.group('swing_handle',bail)


def rim_lock(w=7,d=46,h=8,curve=4):
    tab=s3d.extrude('lock',s3d.stroke(s3d.spline([(-curve,-d/2),(0,0),(curve,d/2)]),t=w),h=h)
    s3d.material(tab,'plastic',color='#343b40')
    return s3d.group('rim_lock',tab)
