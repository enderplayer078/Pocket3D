import sand3d as s3d


def pallet_load():
    base = s3d.at(pallet(), x=-4, y=-7, z=0)
    load = s3d.at(wrapped_load(), x=0, y=1, z=136)
    return s3d.assembly("pallet_load", base, load)


def pallet(w=997, d=1198, h=140, runner_w=101, board_w=100, block_d=79, pitch_x=449, pitch_y=559, t=20, block_h=80):
    runners = s3d.at(s3d.box("bottom_runner", w=runner_w, d=d, h=t), on=s3d.grid(nx=3, px=pitch_x))
    blocks = s3d.at(s3d.box("support_block", w=runner_w, d=block_d, h=block_h+t/10), on=s3d.grid(nx=3, ny=3, px=pitch_x, py=pitch_y), z=t-t/20)
    bearers = s3d.at(s3d.box("cross_bearer", w=w, d=block_d, h=t+t/10), on=s3d.grid(nx=1, ny=3, py=pitch_y), z=t+block_h-t/20)
    deck = s3d.at(s3d.box("deck_board", w=board_w, d=d, h=t), on=s3d.grid(nx=8, px=(w-board_w)/7), z=h-t)
    solid = s3d.join(runners[0], *runners[1:], blocks, bearers, deck)
    s3d.material(solid, "pine", color="#a58a60")
    return s3d.group("pallet", solid)


def wrapped_load(w=1040, d=1240, t=6, lower_z=140, lower_h=300, upper_h=200, bay=310, upper_bay=460, cap_w=895, cap_d=1020, cap_y=-85, slab_x=-8, slab_y=-31):
    half = 2
    third = 3
    corner_setback = t*10
    base = lower_z-t+half
    upper_z = lower_z+lower_h
    sections = []
    for z, width, depth in [(lower_z,w-t*third*half,d-t*third), (upper_z,w,d), (480,1030,1270), (650,995,1264), (870,908,1200)]:
        setback = corner_setback/half if z<=upper_z else corner_setback
        profile = s3d.poly([(-width/half,-depth/half), (width/half-setback,-depth/half), (width/half,-depth/t), (width/half-setback/half,depth/t), (width/half-setback*half,depth/half), (-width/half,depth/half)], fillet=t*third)
        sections.append(s3d.at(profile, x=(width-w)/5, z=z-base))
    for z in [880,900]:
        profile = s3d.poly([(-cap_w/half,-cap_d/half),(cap_w/half-t,-cap_d/half),(cap_w/half,-cap_d/t),(cap_w/half-t/half,cap_d/t),(cap_w/half-t*half,cap_d/half),(-cap_w/half,cap_d/half)],fillet=t*third)
        sections.append(s3d.at(profile, x=-28,y=cap_y,z=z-base))
    pieces = [s3d.loft("wrap_segment", sections[i], sections[i+1]) for i in range(len(sections)-1)]
    solid = s3d.shell(s3d.join(pieces[0], *pieces[1:]), t=t, open="-Z")
    opening = s3d.at(s3d.box("slab_recess",w=cap_w*half/third,d=cap_d-lower_h/half,h=corner_setback),x=slab_x,y=slab_y,z=900-base-t*half)
    solid = s3d.cut(solid, opening)
    walls = s3d.at(s3d.box("lower_divider", w=t*third, d=d, h=lower_h), x=-w/t, z=lower_z-base)
    cross = s3d.at(s3d.box("lower_crosswall", w=bay*half, d=t*half, h=lower_h), on=s3d.grid(nx=1, ny=half, py=bay*half), x=-w/t, z=lower_z-base)
    upper = s3d.at(s3d.box("upper_divider", w=t*third, d=upper_bay, h=lower_h), on=s3d.grid(nx=half, px=w/third), y=-upper_bay+corner_setback, z=upper_z-base)
    middle = s3d.at(s3d.box("middle_crosswall", w=w/third, d=t*half, h=upper_h), y=-bay/half, z=upper_z-base)
    inner = s3d.at(s3d.shell(s3d.box("middle_carton", w=110, d=580, h=upper_h),t=t), x=115, y=bay/half-t*third, z=upper_z-base)
    liner = s3d.at(s3d.box("carton_liner", w=t*third,d=upper_bay*half,h=upper_bay), x=420,y=-bay/half,z=upper_z-base)
    backing = s3d.at(s3d.box("carton_backing",w=t*third,d=cap_d,h=upper_bay+lower_h),x=-474,y=cap_y,z=lower_z-base)
    end_panel = s3d.at(s3d.box("lower_end_panel",w=t*half,d=bay*half,h=lower_h),x=130,y=bay,z=lower_z-base)
    rear_panel = s3d.at(s3d.box("rear_carton_panel",w=t*half,d=bay,h=upper_h*half),x=380,y=upper_bay,z=upper_z-base)
    parts = s3d.group("stack", solid,walls,cross,upper,middle,inner,liner,backing,end_panel,rear_panel)
    s3d.material(parts, "plastic", color="#ded8c7", roughness=0.65)
    slab = s3d.at(top_slab(), x=slab_x, y=slab_y, z=776)
    bands = s3d.at(retaining_bands(), x=-12, y=19.5, z=-30)
    return s3d.group("wrapped_load", parts, slab, bands)


def top_slab(w=613, d=872, h=78, t=5):
    slab = s3d.shell(s3d.box("top_slab", w=w, d=d, h=h), t=t, open="bottom")
    s3d.material(slab, "plastic", color="#c8bd9e", roughness=0.7)
    return s3d.group("top_slab", slab)


def retaining_bands(w=1010, d=397, h=884, band_w=16, t=5, pitch=381, slab_w=613, shoulder_w=895, shoulder_h=810):
    outer = [(-w/2,0),(-w/2,shoulder_h/2),(-shoulder_w/2,shoulder_h),(-slab_w/2,h),(slab_w/2,h),(shoulder_w/2,shoulder_h),(w/2,shoulder_h/2),(w/2,0)]
    inner = [(x+t if x<0 else x-t,z-t) for x,z in reversed(outer)]
    ribbon = s3d.extrude("strap", s3d.poly(outer+inner), h=band_w)
    ribbons = s3d.at(ribbon, on=s3d.grid(nx=1,ny=2,py=pitch), y=band_w/2, rx=90)
    s3d.material(ribbons, "plastic", color="#555747", roughness=0.5)
    return s3d.group("retaining_bands", ribbons)
