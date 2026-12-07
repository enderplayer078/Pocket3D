import sand3d as s3d


def dropper_bottle():
    bottle_placed = s3d.at(bottle(), z=0)
    cap_placed = s3d.at(cap(), z=45)
    return s3d.assembly("dropper_bottle", bottle_placed, cap_placed)


def bottle(d=50, h=54, base=0.33, bottom_r=2, shoulder_z=33, neck_d=33, neck_z=43, wall=3, floor=6):
    r = d / 2
    nr = neck_d / 2
    outline = s3d.poly([(0, base), (r-bottom_r, base), s3d.tangent_arc(to=(r, base+bottom_r)), (r, shoulder_z), s3d.spline([(r, shoulder_z), (r-1, shoulder_z+4), (nr+2, neck_z-2), (nr, neck_z)]), (nr,h), (nr-wall,h), (nr-wall,neck_z), (r-wall,shoulder_z), (r-wall,floor), (0,floor)])
    solid = s3d.revolve("glass_bottle", outline)
    s3d.material(solid, "glass", color="#653717")
    return s3d.group("bottle_group", solid)


def cap(d=36, h=24, skirt_d=32, ring_d=36, ring_z=1, ring_h=2, middle_z=6, middle_d=34, top_start=9, rim=1, roof=5, wall=1.5, stem_bottom=-27, stem_r=4.5, stem_tip_r=2.5):
    r=d/2
    sr=skirt_d/2
    outline=s3d.poly([(sr-wall,0),(sr,0),(ring_d/2-rim,ring_z),s3d.tangent_arc(to=(ring_d/2,ring_z+rim)),s3d.tangent_arc(to=(sr,ring_z+ring_h)),(sr,middle_z),(middle_d/2,middle_z+rim),(sr,middle_z+ring_h),(sr,top_start),(r,top_start),(r,h-rim),s3d.tangent_arc(to=(r-rim,h)),(0,h),(0,h-roof),(r-wall,h-roof),(r-wall,top_start+rim),(sr-wall,top_start)])
    solid=s3d.revolve("cap",outline)
    stem=s3d.revolve("dropper_stem",[(0,stem_bottom),(stem_tip_r,stem_bottom),(stem_r-1,stem_bottom+5),(stem_r,ring_h),(stem_r-1,h-roof+rim),(0,h-roof+rim)])
    s3d.material(solid,"plastic",color="#191919")
    s3d.material(stem,"glass",color="#eeeeee")
    bulb_placed=s3d.at(bulb(),z=h-1)
    return s3d.group("cap_group",solid,stem,bulb_placed)


def bulb(d=16, h=24.61, collar_d=18, collar_h=2, dome_h=7):
    r=d/2
    solid=s3d.revolve("rubber_bulb", s3d.poly([(0,0),(collar_d/2,0),(collar_d/2,collar_h),(r,collar_h*2),(r,h-dome_h),s3d.spline([(r,h-dome_h),(r-1,h-3),(r/2,h-0.5),(0,h)],tangents=((0,1),(-1,0)))]))
    s3d.material(solid,"rubber",color="#242424")
    return s3d.group("bulb_group",solid)
