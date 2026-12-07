import sand3d as s3d


def wrench():
    hand = s3d.at(hand_01(), x=17, y=47.5)
    tooth = s3d.at(tooth_01(), x=30.5, y=-138, z=1)
    s3d.joint('joint_tooth_01_joint_00', tooth, on=s3d.local(hand, x=-31, y=-159.5, z=11), kind='revolute', axis='+Z', range=(-80, 0))
    return s3d.assembly('wrench', hand, tooth)


def hand_01(cx=17, cy=47.5, h=19, tip_x=44, tip_y=224, tip_r=20, hole_d=12, groove_w=17, pitch=19, recess=3, pivot_x=-14, pivot_y=-112, tooth_pitch=4):
    outline = s3d.poly([(tip_x+tip_r-cx,tip_y-cy),(64-cx,-124-cy),(65-cx,-132-cy),(23-cx,-147-cy),(pivot_x-cx,pivot_y-groove_w-cy),s3d.arc(center=(pivot_x-cx,pivot_y-cy), r=groove_w, start=270, end=90),(0-cx,-80-cy),(cx-cx,-62-cy),(tip_x-tip_r-cx,-43-cy),(tip_x-tip_r-cx,tip_y-cy),s3d.arc(center=(tip_x-cx,tip_y-cy), r=tip_r, start=180, end=0)])
    solid = s3d.extrude('handle', outline, h=h)
    solid = s3d.chamfer(solid, d=h/10, edges='top bottom')
    solid = s3d.hole(solid, d=hole_d, on=(tip_x-cx,tip_y-cy))
    for sign in [1,-1]:
        face = s3d.local(solid, z=h if sign>0 else 0, rx=0 if sign>0 else 180)
        frames = s3d.grid(nx=1, ny=5, py=pitch, on=face.move(x=tip_x-cx, y=sign*(8*pitch-cy)))
        solid = s3d.pocket(solid, s3d.rect(w=groove_w, d=pitch/2, r=recess/2), depth=recess, on=frames)
        for y,length in [(pitch*2,pitch/2),(-pitch,pitch*4.5),(pitch*4,pitch*2.5)]:
            solid = s3d.pocket(solid, s3d.rect(w=groove_w, d=length, r=recess/2), depth=recess, on=face.move(x=tip_x-cx, y=sign*(y-cy)))
        solid = s3d.pocket(solid, s3d.rect(w=groove_w, d=hole_d*2, r=recess), depth=recess/2, on=face.move(x=tip_x-cx, y=sign*(tip_y-hole_d/2-cy)))
        solid = s3d.pocket(solid, s3d.circle(d=tip_r*2), depth=recess*2, on=face.move(x=pivot_x-cx, y=sign*(pivot_y-cy)))
    solid = s3d.at(solid, z=(22-h)/2)
    support = s3d.at(s3d.cylinder('pivot_support', d=groove_w*2, h=h/3), x=pivot_x-cx, y=pivot_y-cy, z=(22-h/3)/2)
    pin = s3d.at(s3d.cylinder('pivot_pin', d=hole_d, h=22), x=pivot_x-cx, y=pivot_y-cy)
    solid = s3d.join(solid, support, pin)
    tool = s3d.box('jaw_grooves', w=tooth_pitch/2, d=tooth_pitch, h=22)
    tools = s3d.at(tool, on=s3d.grid(nx=10, px=tooth_pitch, on=s3d.local(solid, x=44-cx, y=-140-cy, rz=20)))
    solid = s3d.cut(solid, tools)
    s3d.material(solid, 'steel', color='#777b7e')
    return s3d.group('hand_01', solid)


def tooth_01(cx=30.5, cy=-138, h=14, pivot_x=-14, pivot_y=-112, pivot_r=20, tooth_pitch=4):
    def pt(x,y):
        return (x-cx,y-cy)
    profile = s3d.poly([pt(-47,-97), s3d.spline([pt(-29,-142),pt(-10,-160),pt(51,-183),pt(69,-185),pt(95,-171),pt(108,-140)]), pt(100,-136), pt(77,-160), pt(15,-142), pt(pivot_x+pivot_r,-137), pt(pivot_x+pivot_r,pivot_y), s3d.arc(center=pt(pivot_x,pivot_y), r=pivot_r, start=0, end=140), pt(-43,-93)])
    jaw = s3d.extrude('hook', profile, h=h)
    jaw = s3d.at(jaw, z=(pivot_r-h)/2)
    boss = s3d.at(s3d.cylinder('pivot_boss', d=pivot_r*2, h=pivot_r), x=pivot_x-cx, y=pivot_y-cy)
    neck = s3d.extrude('neck', profile, h=pivot_r)
    limit = s3d.at(s3d.box('neck_extent', w=pivot_r*2, d=pivot_r*3/2, h=pivot_r), x=pivot_x-cx, y=pivot_y-cy-pivot_r*3/4)
    neck = s3d.intersect(neck, limit)
    jaw = s3d.join(jaw, boss, neck)
    jaw = s3d.hole(jaw, d=pivot_r*3/4, on=pt(pivot_x,pivot_y))
    slot = s3d.at(s3d.box('tongue_slot', w=pivot_r*3, d=pivot_r*3, h=h/2), x=pivot_x-cx-pivot_r/2, y=pivot_y-cy, z=(pivot_r-h/2)/2)
    jaw = s3d.cut(jaw, slot)
    cutter = s3d.box('serration', w=tooth_pitch/2, d=tooth_pitch, h=pivot_r)
    cutters = s3d.at(cutter, on=s3d.grid(nx=8, px=tooth_pitch, on=s3d.local(jaw, x=55-cx, y=-155-cy, rz=-18)))
    jaw = s3d.cut(jaw, cutters)
    s3d.material(jaw, 'steel', color='#777b7e')
    return s3d.group('tooth_01', jaw)
