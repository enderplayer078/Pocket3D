import sand3d as s3d


def basin():
    body = s3d.at(basin_body(), x=-19.17, y=22)
    front = s3d.at(handle_extension(), x=-19.17, y=-207, z=116)
    back = s3d.at(opposite_handle(), x=-19.17, y=182, z=32)
    return s3d.assembly('basin', body, front, back)


def basin_body(r=210, bottom_r=179, rim_r=231.3, h=157, t=2.5, floor_h=7, step_h=32, panel_h=94, rim_h=136, clip=211, ribs=18, rib_d=12, notch_w=250, notch_inner=120, notch_y=151, floor_y=100):
    shell = s3d.revolve('stepped_wall', s3d.poly([(bottom_r-t,floor_h-t),(bottom_r-t,step_h-t),(r-t,step_h-t),(r,step_h+8),(r,panel_h),(r+11,panel_h+4),(r+11,rim_h),(rim_r,rim_h+5),(rim_r,h-5),(rim_r-5,h),(r-17,h),(r-17,rim_h),(r-10,rim_h-t),(r-10,panel_h+4),(r-t,panel_h-t),(r-t,step_h+8),(r-8,step_h),(bottom_r,step_h),(bottom_r,floor_h-t)]))
    limit = s3d.at(s3d.box('limit', w=rim_r*3, d=rim_r*3, h=h*2), y=clip-rim_r*1.5)
    shell = s3d.intersect(shell, limit)
    floor=s3d.at(s3d.cylinder('floor',d=bottom_r*2,h=t),z=floor_h-t)
    floor=s3d.intersect(floor,s3d.at(s3d.box('floor_limit',w=rim_r*3,d=rim_r*3,h=step_h),y=floor_y-rim_r*1.5))
    shell=s3d.join(shell,floor)
    notch=s3d.extrude('rear_clearance',s3d.poly([(-notch_w/2,r*2),(-notch_inner/2,notch_y),(notch_inner/2,notch_y),(notch_w/2,r*2)]),h=rim_h)
    shell=s3d.cut(shell,s3d.copy(notch))
    rib=s3d.at(s3d.cylinder('rib',d=rib_d,h=rim_h-step_h),z=step_h)
    rib=s3d.at(rib,on=s3d.ring(n=ribs,r=r-rib_d,start=4))
    shell=s3d.join(shell,rib)
    shell=s3d.cut(shell,notch)
    bridge=s3d.at(s3d.box('rear_step',w=r,d=step_h+t*4,h=t),y=floor_y+step_h-t*4,z=step_h-t)
    riser=s3d.at(s3d.box('rear_riser',w=r,d=t,h=step_h-floor_h),y=floor_y,z=floor_h-t/2)
    shell=s3d.join(shell,bridge,riser)
    pad=s3d.at(s3d.cylinder('pad',d=108,h=t),z=floor_h-t/2)
    spoke=s3d.at(s3d.box('spoke',w=8,d=60,h=t),y=72,z=floor_h-t/2)
    shell=s3d.join(shell,pad,s3d.at(spoke,on=s3d.ring(n=6,r=0)))
    s3d.material(shell, 'plastic', color='#999b9c')
    return s3d.group('basin_body', shell)


def handle_extension(w=248, d=118, h=21, radius=12, hole_w=76, hole_d=35, pitch=128, hole_angle=16):
    outline=s3d.poly([(-w/2,d/2),(-w/2,-d/6),(-w/2+radius,-d/3),(-w/3,-d/2),(0,-d/2-radius),(w/3,-d/2),(w/2-radius,-d/3),(w/2,-d/6),(w/2,d/2)],fillet=radius)
    solid=s3d.at(s3d.extrude('handle',outline,h=h),z=20)
    tool=s3d.at(s3d.extrude('opening',s3d.rect(hole_w,hole_d,r=radius),h=h*3),x=pitch/2,y=-radius,rz=hole_angle)
    image=s3d.transform(s3d.copy(tool),mirror='x')
    solid=s3d.cut(solid,tool,image)
    s3d.fillet(solid,r=3)
    s3d.material(solid,'plastic',color='#999b9c')
    tongue=s3d.at(tapered_tongue(),x=-1.8,y=-67,z=-4)
    return s3d.group('handle_extension',solid,tongue)


def tapered_tongue(w=39, d=101.5, h=52.4):
    tongue = s3d.loft('tongue', s3d.station(z=0,w=w/2,d=d/8,y=-d/2+d/16,n=3), s3d.station(z=h*0.6,w=w*0.8,d=d*0.7,y=-d*0.1,n=4), s3d.station(z=h,w=w,d=d*0.8,y=d*0.1,n=4))
    s3d.material(tongue, 'plastic', color='#66696b')
    return s3d.group('tapered_tongue', tongue)


def opposite_handle(w=250, d=78, h=125, opening_w=120, opening_d=30, rim_t=21):
    outline=s3d.poly([(-w/2,15),(-62,-d/2),(62,-d/2),(w/2,15),(94,d/2),(-94,d/2)],fillet=8)
    solid=s3d.extrude('handle_wall',outline,h=h)
    solid=s3d.pocket(solid,s3d.rect(opening_w,opening_d,r=12),on=solid.face('top').move(y=6),depth=h+1)
    under=s3d.at(s3d.box('undercut',w=w*2,d=d*2,h=h-rim_t),y=d-opening_d/2)
    solid=s3d.cut(solid,under)
    s3d.material(solid, 'plastic', color='#999b9c')
    foot=s3d.at(support_foot(),x=-88.8,y=-10,z=-32)
    twin=s3d.transform(s3d.copy(foot),mirror='x')
    return s3d.group('opposite_handle',solid,foot,twin)


def support_foot(w=55,d=49,h=40):
    solid=s3d.extrude('foot',s3d.rect(w,d,r=8),h=h,taper=-3)
    s3d.material(solid,'plastic',color='#66696b')
    return s3d.group('support_foot',solid)
