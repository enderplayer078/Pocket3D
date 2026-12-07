import sand3d as s3d


def candlestick():
    foot_placed = s3d.at(foot(), z=0.3)
    turned_stem_placed = s3d.at(turned_stem(), z=38)
    return s3d.assembly("candlestick", foot_placed, turned_stem_placed)


def foot(r=44.4, rim_r=43, rim_h=5, groove_r=40, groove_h=9, step_r=41.5, step_h=11.7, mound_r=19, mound_h=17, neck_r=15, neck_h=28, ring_root=12, root_h=32, ring_r=14, ring_h=34, ring_top=35, groove_top=37, bead_r=12.5, bead_h=39, tip_r=9, h=41.7):
    profile = [(0,0),(r,0),(rim_r,rim_h),(groove_r,groove_h),(step_r,step_h),(mound_r,mound_h),(neck_r,neck_h),(ring_root,root_h),(ring_r,ring_h),(ring_r,ring_top),(ring_root,groove_top),(bead_r,bead_h),(tip_r,h),(0,h)]
    solid = s3d.revolve("turned_foot", profile)
    s3d.material(solid, "brushed_steel", color="#8a8a86")
    return s3d.group("foot_group", solid)


def turned_stem(base=38, root_r=9, root_h=42, skirt_r=16, skirt_h=47, flare_r=19, flare_h=51, shoulder_h=55, shaft_r=10, shaft_start=77, shaft_end=98, upper_flare_h=112, pinch_start=125, pinch_r=7.5, pinch_h=129, neck_r=8, neck_h=132, bulb_r=13, bulb_start=143, bulb_max=14, bulb_h=147, bulb_end=151, tip_h=155, tip_r=11, h=160):
    profile = [(0,0),(root_r,0),(root_r,root_h-base),(skirt_r,skirt_h-base),(flare_r,flare_h-base),(skirt_r,shoulder_h-base),(shaft_r,shaft_start-base),(shaft_r,shaft_end-base),(flare_r,upper_flare_h-base),(root_r,pinch_start-base),(pinch_r,pinch_h-base),(neck_r,neck_h-base),(bulb_r,bulb_start-base),(bulb_max,bulb_h-base),(bulb_r,bulb_end-base),(root_r,tip_h-base),(tip_r,h-base),(0,h-base)]
    solid = s3d.revolve("turned_stem", profile)
    s3d.material(solid, "brushed_steel", color="#8a8a86")
    top_plate_placed = s3d.at(top_plate(), z=119)
    return s3d.group("turned_stem_group", solid, top_plate_placed)


def top_plate(w=50, h=6, t=1.2, collar_d=14, collar_h=4):
    solid = s3d.revolve("plate", [(0,h-t),(w/2,0),(w/2,t),(0,h)])
    collar = s3d.at(s3d.cylinder("collar", d=collar_d, h=collar_h), z=h-t)
    solid = s3d.join(solid, collar)
    s3d.material(solid, "brushed_steel", color="#8a8a86")
    rod_placed = s3d.at(rod(), z=4)
    return s3d.group("top_plate_group", solid, rod_placed)


def rod(w=11, h=113.2, tip_h=4):
    solid = s3d.cylinder("rod", d=w, h=h-tip_h)
    tip = s3d.at(s3d.dome("tip", d=w, h=tip_h), z=h-tip_h-w/100)
    solid = s3d.join(solid, tip)
    s3d.material(solid, "brushed_steel", color="#8a8a86")
    return s3d.group("rod_group", solid)
