import sand3d as s3d


def countertop_machine():
    root = s3d.at(housing(), z=0)
    slide = s3d.at(pump(), x=45.5, y=69.5, z=15)
    knob = s3d.at(button(), x=-73.5, y=-75.5, z=116)
    s3d.joint('joint_pump_01_joint_00', slide, on=s3d.local(root, x=10, y=0, z=0), kind='prismatic', axis='+Y', range=(-111.6,0))
    s3d.joint('joint_button_01_joint_00', knob, on=s3d.local(root, x=-71, y=-76, z=123), kind='continuous', axis='+X')
    return s3d.assembly('countertop_machine', root, slide, knob)


def housing(length=180, bed_w=104, bed_l=173, bed_x=31, bottom=10, top=72, wall=4, plate_w=16, plate_d=59, plate_h=33, high=120, shoulder=76, left=-80, right=100, shelf=94):
    low = bottom-wall
    slope = -top/2
    profile = s3d.poly([(left,low),(right,low),(right,plate_w+wall/2),(right-wall*4,bottom*4),(right+wall,top-wall*2),(shoulder,high),(42,high),(slope,high-plate_w),(slope,shelf),(-plate_d,shelf),(-top+wall,top-wall/2),(-shoulder,top-wall/2),(-shoulder,top-wall*5),(-top-wall/2,top-wall*5-wall/2),(left,plate_h)])
    main = s3d.at(s3d.extrude('housing', profile, h=length), y=wall, rx=90)
    end_profile = s3d.poly([(-length+wall,low),(wall,low),(wall,high-bottom),(-wall/2,high-wall/2),(-length+plate_d-wall*3,high-wall/2),(-length+plate_d-wall*5,high-bottom),(-length+plate_d-wall*5,top+bottom),(-length+wall*3,top+wall*2),(-length+wall,top)])
    trim = s3d.at(s3d.extrude('end_shape', end_profile, h=bed_w*2), x=-bed_w, rx=90, rz=90)
    main = s3d.fillet(s3d.intersect(main,trim), r=wall)
    half = (bed_w-plate_w)/2
    deck_profile = s3d.poly([(-half,0),(half,0),(half-wall*2,bottom),(-half+wall,bottom)])
    deck = s3d.at(s3d.extrude('bed_top', deck_profile, h=bed_l), x=bed_x+wall/2, y=bed_l, z=top-wall*3, rx=88)
    upper_rib = s3d.at(s3d.box('upper_rib', w=wall, d=bed_l, h=wall*2), x=bed_x+wall/2, y=bed_l/2, z=top-plate_w, rx=-2)
    floor = s3d.at(s3d.box('bed_bottom', w=bed_w, d=bed_l, h=wall), x=bed_x, y=bed_l/2, z=bottom)
    lower_rib = s3d.at(s3d.box('lower_rib', w=wall, d=bed_l, h=wall*2), x=bed_x+wall/2, y=bed_l/2, z=bottom+wall)
    end = s3d.at(s3d.box('bed_end', w=bed_w, d=wall*3, h=top-bottom), x=bed_x, y=bed_l-wall, z=bottom)
    end = s3d.fillet(end, r=wall)
    px = -plate_d-wall
    plate = s3d.at(s3d.box('upright', w=plate_w, d=plate_d, h=plate_h), x=px, y=-shoulder, z=high-plate_w)
    plate = s3d.fillet(plate, r=wall/2)
    wire = s3d.wire('loop', path=[(px,-shoulder-plate_d/2,high+plate_w),(top-plate_h,-shoulder-bed_w/2,high+plate_w),(top-plate_h,-shoulder+bed_w/2,high+plate_w),(px,-shoulder+plate_d/2,high+plate_w)], d=wall, fillet=wall)
    legs = s3d.at(s3d.cylinder('plate_support', d=wall, h=plate_h), on=s3d.grid(nx=1, ny=2, py=plate_d-wall*2), x=px, y=-shoulder, z=top)
    side = s3d.at(s3d.cylinder('side_knob', d=plate_h, h=wall*3), x=left-wall*2, y=0, z=top-bottom, rx=-90)
    stem = s3d.at(s3d.cylinder('knob_stem', d=wall*2, h=plate_w), x=left-wall*2, y=-plate_w, z=top-bottom, rx=-90)
    bracket = s3d.at(s3d.tube('root_bracket', d=plate_h, d_in=plate_h-wall*3, h=plate_w), x=shoulder-plate_w, y=wall*3, z=bottom*4, rx=90)
    mount = s3d.extrude('mount_plate', s3d.rect(w=plate_h+wall, d=plate_h+wall*2, r=wall*2), h=wall)
    mount = s3d.hole(mount, d=plate_h-wall*3)
    mount = s3d.at(mount, x=shoulder-plate_w, y=wall*2, z=bottom*4, rx=90)
    foot = s3d.at(s3d.box('mount_foot', w=plate_h+wall, d=plate_h, h=wall), x=shoulder-plate_w, y=wall, z=plate_w)
    cup = s3d.at(s3d.tube('curved_bracket', d=plate_h, d_in=plate_h-wall*2, h=plate_w), x=left-wall*2, y=-top+wall, z=top-plate_w-wall)
    trim_cup = s3d.at(s3d.box('cup_opening', w=plate_h, d=plate_h, h=plate_h), x=left-wall*2-plate_h/2, y=-top+wall, z=top-plate_w-wall*2)
    cup = s3d.cut(cup,trim_cup)
    feet = s3d.at(s3d.cylinder('foot', d=plate_w+wall, h=low+wall/2), on=s3d.grid(nx=2, ny=2, px=top*2, py=high+plate_w), y=-length/2, z=0)
    s3d.material(main, 'painted_metal', color='#b5b9b7')
    for item in [deck,floor,end,plate,wire,legs,side,stem,bracket,cup,mount,foot,upper_rib,lower_rib]:
        s3d.material(item, 'aluminium', color='#a0a4a3')
    s3d.material(feet, 'rubber', color='#454746')
    return s3d.group('housing_group', main, deck, floor, end, plate, wire, legs, side, stem, bracket, cup, feet, mount, foot,upper_rib,lower_rib)


def pump(w=115, d=201, h=49, shaft_d=19, shaft_x=14.5, end_l=40, wall=4):
    shaft = s3d.at(s3d.cylinder('pump_rod', d=shaft_d, h=d-end_l), x=shaft_x, y=-d/2, z=26, rx=-90)
    upper = [(-w/2,18),(-w/2,35),(-54,42),(-25,47),(32,h),(48,46)]
    lower = [(w/2,15),(w/2,8),(49,1),(35,0),(-48,11)]
    cheek = s3d.extrude('end_cheek', s3d.poly(upper+lower, fillet=wall), h=end_l)
    cheek = s3d.fillet(cheek, r=wall/2, edges='top bottom')
    opening = s3d.poly([(20,39),(49,41),(w,41),(w,15),(48,21),(20,29)], fillet=wall/2)
    tool = s3d.at(s3d.extrude('hook_opening', opening, h=end_l-wall*3), z=-wall)
    cheek = s3d.cut(cheek,tool)
    cheek = s3d.at(cheek, y=d/2, rx=90)
    s3d.material(shaft, 'chrome', color='#9b9e9d')
    s3d.material(cheek, 'painted_metal', color='#878b89')
    return s3d.group('pump_group', shaft, cheek)


def button(w=5, d=15, h=14):
    solid = s3d.at(s3d.extrude('button', s3d.ellipse(w=h, d=d), h=w), x=-w/2, z=h/2, ry=90)
    s3d.material(solid, 'plastic', color='#343a3c')
    return s3d.group('button_group', solid)
