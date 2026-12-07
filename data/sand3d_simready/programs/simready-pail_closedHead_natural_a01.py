import sand3d as s3d


def barrel():
    body = s3d.at(barrel_body(), z=0)
    lid = s3d.at(top_band(), z=257)
    return s3d.assembly("barrel", body, lid)


def barrel_body(w=262.8, d=263.4, h=260, foot_w=232, foot_d=226, band_w=252, band_d=250, band_h=60):
    body = s3d.loft("body", s3d.station(z=0,w=foot_w,d=foot_d), s3d.station(z=6,w=249,d=242), s3d.station(z=20,w=band_w,d=band_d), s3d.station(z=band_h,w=band_w,d=band_d), s3d.station(z=108,w=260,d=258), s3d.station(z=155,w=w,d=d), s3d.station(z=203,w=260,d=259), s3d.station(z=h,w=244,d=244))
    s3d.material(body, "plastic", color="#245889", roughness=0.34)
    return s3d.group("barrel_body", body)


def top_band(w=258,d=250,h=84, floor_h=62, recess_r=66, groove_d=237, groove_in=213, groove_depth=5, slope_front=28, slope_drop=56, seam_h=5, edge_r=2):
    lid = s3d.extrude("lid",s3d.ellipse(w=w,d=d),h=h-seam_h)
    lid = s3d.fillet(lid,r=edge_r)
    lid = s3d.at(lid,z=seam_h)
    seam = s3d.extrude("seam",s3d.ellipse(w=w-10,d=d-4),h=seam_h+edge_r)
    lid = s3d.join(lid,seam)
    recess = s3d.poly([(-recess_r,-d), (recess_r,-d), (recess_r,0), s3d.arc(center=(0,0),r=recess_r,start=0,end=180)])
    tool = s3d.at(s3d.extrude("recess",recess,h=h),z=floor_h)
    lid = s3d.cut(lid,tool)
    groove = s3d.at(s3d.tube("rim_groove",d=groove_d,d_in=groove_in,h=groove_depth+edge_r),z=h-groove_depth)
    lid = s3d.cut(lid,groove)
    slope = s3d.poly([(-d,h-slope_drop*2),(-d/2,h-slope_drop),(-slope_front,h),(-slope_front,h*2),(-d,h*2)])
    cutter = s3d.at(s3d.extrude("slope",slope,h=w*2,both=True),rx=90,rz=90)
    lid = s3d.cut(lid,cutter)
    s3d.material(lid,"plastic",color="#245889",roughness=0.34)
    strip = s3d.at(top_strip(),z=floor_h-2)
    return s3d.group("top_band",lid,strip)


def top_strip(w=132,d=173,h=2,cap_y=-61,grip_y=31,lid_w=258,lid_d=250):
    profile = s3d.poly([(-w/2,-d+w/2),(w/2,-d+w/2),(w/2,0),s3d.arc(center=(0,0),r=w/2,start=0,end=180)])
    solid = s3d.extrude("deck",profile,h=h)
    limit = s3d.extrude("deck_limit",s3d.ellipse(w=lid_w,d=lid_d),h=h)
    solid = s3d.intersect(solid,limit)
    s3d.material(solid,"plastic",color="#245889",roughness=0.34)
    cap = s3d.at(screw_cap(),y=cap_y,z=h-1)
    grip = s3d.at(bridge_grip(),y=grip_y,z=h-1)
    return s3d.group("top_strip",solid,cap,grip)


def screw_cap(d=63,h=24,base_d=68,base_h=5,well_d=38,well_depth=10,center_d=23):
    base = s3d.cylinder("cap_base",d=base_d,h=base_h)
    cap = s3d.at(s3d.cylinder("cap",d=d,h=h-base_h+1),z=base_h-1)
    cap = s3d.join(base,cap)
    cap = s3d.hole(cap,d=well_d,depth=well_depth,on=cap.face("top"))
    center = s3d.at(s3d.cylinder("center",d=center_d,h=well_depth-3),z=h-well_depth-1)
    cap = s3d.join(cap,center)
    s3d.material(cap,"plastic",color="#1b2631",roughness=0.32)
    return s3d.group("screw_cap",cap)


def bridge_grip(w=20,d=88,h=28,gap_d=69,gap_h=15,r=6):
    grip = s3d.box("grip",w=w,d=d,h=h)
    grip = s3d.fillet(grip,r=r)
    opening = s3d.at(s3d.extrude("opening",s3d.rect(w=gap_d,d=gap_h,r=r),h=w*2,both=True),rx=90,rz=90,z=gap_h/2)
    grip = s3d.cut(grip,opening)
    s3d.material(grip,"plastic",color="#245889",roughness=0.34)
    return s3d.group("bridge_grip",grip)
