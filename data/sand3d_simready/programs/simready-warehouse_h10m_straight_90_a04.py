import sand3d as s3d


def shelter():
    frame = s3d.at(shelter_frame(), x=4997.5, y=-4500, z=1200)
    return s3d.assembly('shelter', frame)


def shelter_frame(w=10000, d=10100, floor_t=100, roof_t=200, roof_z=10200, wall_h=10400, post=380, post_h=8100, chord=80, truss_h=925, lip_d=900, lip_h=200, lip_z=10900, shift=2.5, inset=450, rail_z=2760, rail_pitch=1736, beam_z=9545):
    floor = s3d.at(s3d.box('floor', w=w, d=d, h=floor_t), x=shift, y=-inset)
    wall = s3d.at(s3d.box('wall', w=w, d=floor_t, h=wall_h), x=shift, y=d/2-floor_t/2-inset)
    roof = s3d.at(s3d.box('roof', w=w, d=d, h=roof_t), x=shift, y=-inset, z=roof_z)
    lip = s3d.at(s3d.box('raised_lip', w=w, d=lip_d, h=lip_h), x=shift, y=d/2-inset+lip_d/2-floor_t/2, z=lip_z)
    fascia = s3d.at(s3d.box('upstand', w=w, d=floor_t, h=lip_z-roof_z+floor_t), x=shift, y=d/2-inset-floor_t/2, z=roof_z)
    solids = [floor, wall, roof, lip, fascia]
    for x in (-w/2+post/2, w/2-post/2):
        solids.append(s3d.at(s3d.box('post', w=post, d=post, h=post_h), x=x+shift, y=-d/2+post/2-inset, z=floor_t/2))
        solids.append(s3d.at(s3d.box('wall_post', w=post/2, d=post, h=post_h), x=x+shift, y=d/2-post/2-inset, z=floor_t/2))
        solids.append(s3d.at(s3d.box('foot_bracket', w=post, d=post, h=post*2), x=x+shift, y=-d/2+post-inset, z=floor_t))
    for i in range(4):
        solids.append(s3d.at(s3d.box('wall_rail', w=w, d=roof_t, h=floor_t), x=shift, y=d/2-inset-roof_t/2, z=rail_z+i*rail_pitch))
    solids.append(s3d.at(s3d.box('wall_sill', w=w, d=roof_t, h=rail_z/3), x=shift, y=d/2-inset-roof_t/2, z=floor_t))
    for i in range(1,5):
        solids.append(s3d.at(s3d.box('roof_rib', w=w, d=roof_t/2, h=roof_z-beam_z), x=shift, y=-inset-d/2+i*d/5, z=beam_z))
    for x in (-w/2+chord/2, w/2-chord/2):
        for z in (roof_z-truss_h, roof_z-chord):
            solids.append(s3d.at(s3d.box('side_chord', w=chord, d=d, h=chord), x=x+shift, y=-inset, z=z))
        for i in range(10):
            y=-d/2-inset+i*d/10
            solids.append(s3d.wire('diagonal', path=[(x+shift,y,roof_z-chord),(x+shift,y+d/20,roof_z-truss_h),(x+shift,y+d/10,roof_z-chord)], d=chord/2))
    for y in (-d/2+chord/2-inset, d/2-chord/2-inset):
        for z in (roof_z-truss_h, roof_z-chord):
            solids.append(s3d.at(s3d.box('cross_chord', w=w, d=chord, h=chord), x=shift, y=y, z=z))
        for i in range(10):
            x=-w/2+shift+i*w/10
            solids.append(s3d.wire('cross_brace', path=[(x,y,roof_z-chord),(x+w/20,y,roof_z-truss_h),(x+w/10,y,roof_z-chord)], d=chord/2))
    base = s3d.group('fixed_frame', solids)
    s3d.material(base, kind='painted_metal', color='#73787b')
    fan=s3d.at(fan_blades(), on=s3d.local(base, x=-4849.5,y=3530.5,z=2892))
    s3d.joint('joint_sm_blades_a01_joint_00', fan, s3d.local(base,x=-4786.5,y=3511,z=3100),kind='continuous',axis='+X')
    a=s3d.at(button_one(),on=s3d.local(base,x=4162,y=4365,z=1664))
    s3d.joint('joint_sm_button1_a01_joint_00',a,s3d.local(base,x=4162,y=4361,z=1672),kind='prismatic',axis='+Y',range=(0,2))
    b=s3d.at(button_two(),on=s3d.local(base,x=4184.5,y=4365,z=1664))
    s3d.joint('joint_sm_button2_a01_joint_00',b,s3d.local(base,x=4184.5,y=4360,z=1672),kind='prismatic',axis='+Y',range=(0,2))
    c=s3d.at(button_three(),on=s3d.local(base,x=4207,y=4365,z=1664))
    s3d.joint('joint_sm_button3_a01_joint_00',c,s3d.local(base,x=4207,y=4360,z=1672),kind='prismatic',axis='+Y',range=(0,2))
    e=s3d.at(button_four(),on=s3d.local(base,x=4162,y=4365,z=1641))
    s3d.joint('joint_sm_button4_a01_joint_00',e,s3d.local(base,x=4162,y=4361,z=1650),kind='prismatic',axis='+Y',range=(0,2))
    f=s3d.at(button_five(),on=s3d.local(base,x=4184.5,y=4365,z=1641))
    s3d.joint('joint_sm_button5_a01_joint_00',f,s3d.local(base,x=4184.5,y=4360,z=1649),kind='prismatic',axis='+Y',range=(0,2))
    g=s3d.at(button_six(),on=s3d.local(base,x=4207,y=4365,z=1641))
    s3d.joint('joint_sm_button6_a01_joint_00',g,s3d.local(base,x=4207,y=4360,z=1649),kind='prismatic',axis='+Y',range=(0,2))
    j=s3d.at(button_seven(),on=s3d.local(base,x=4162,y=4365,z=1619))
    s3d.joint('joint_sm_button7_a01_joint_00',j,s3d.local(base,x=4162,y=4361,z=1627),kind='prismatic',axis='+Y',range=(0,2))
    k=s3d.at(button_eight(),on=s3d.local(base,x=4184.5,y=4365,z=1619))
    s3d.joint('joint_sm_button8_a01_joint_00',k,s3d.local(base,x=4184.5,y=4360,z=1627),kind='prismatic',axis='+Y',range=(0,2))
    l=s3d.at(button_nine(),on=s3d.local(base,x=4207,y=4365,z=1619))
    s3d.joint('joint_sm_button9_a01_joint_00',l,s3d.local(base,x=4207,y=4360,z=1627),kind='prismatic',axis='+Y',range=(0,2))
    m=s3d.at(button_ten(),on=s3d.local(base,x=4229.5,y=4365,z=1664))
    s3d.joint('joint_sm_button10_a01_joint_00',m,s3d.local(base,x=4229.5,y=4361,z=1672),kind='prismatic',axis='+Y',range=(0,2))
    n=s3d.at(button_eleven(),on=s3d.local(base,x=4229.5,y=4365,z=1641))
    s3d.joint('joint_sm_button11_a01_joint_00',n,s3d.local(base,x=4229.5,y=4360,z=1649),kind='prismatic',axis='+Y',range=(0,2))
    p=s3d.at(button_twelve(),on=s3d.local(base,x=4229.5,y=4365,z=1619))
    s3d.joint('joint_sm_button12_a01_joint_00',p,s3d.local(base,x=4229.5,y=4361,z=1627),kind='prismatic',axis='+Y',range=(0,2))
    q=s3d.at(button_thirteen(),on=s3d.local(base,x=4252,y=4365,z=1664))
    s3d.joint('joint_sm_button13_a01_joint_00',q,s3d.local(base,x=4252,y=4362,z=1672),kind='prismatic',axis='+Y',range=(0,2))
    r=s3d.at(button_fourteen(),on=s3d.local(base,x=4252,y=4365,z=1641))
    s3d.joint('joint_sm_button14_a01_joint_00',r,s3d.local(base,x=4252,y=4362,z=1649),kind='prismatic',axis='+Y',range=(0,2))
    t=s3d.at(button_fifteen(),on=s3d.local(base,x=4252,y=4365,z=1619))
    s3d.joint('joint_sm_button15_a01_joint_00',t,s3d.local(base,x=4252,y=4362,z=1627),kind='prismatic',axis='+Y',range=(0,2))
    return s3d.group('shelter_frame',base,fan,a,b,c,e,f,g,j,k,l,m,n,p,q,r,t)


def fan_blades(w=126, d=405, h=410):
    hub=s3d.at(s3d.cylinder('hub', d=d/3, h=w/2), x=w/2, z=h/2, ry=-90)
    blade=s3d.extrude('blade', s3d.poly(pts=[(0,0),(d/2,-d/5),(d/2,d/8),(d/3,d/3),(d/6,d/8)]), h=w/3)
    blades=s3d.at(blade, on=s3d.ring(n=3, r=0), x=0)
    rotor=s3d.group('rotor',hub,s3d.at(s3d.group('blades',blades), x=-w/2, z=h/2, ry=90))
    s3d.material(rotor, kind='aluminium', color='#9c9fa1')
    return rotor


def button_one(w=17,d=12,h=17):
    return s3d.group('button_one', key_solid(w=w,d=d,h=h))
def key_solid(w,d,h):
    key=s3d.box('key',w=w,d=d,h=h)
    s3d.material(key,kind='plastic',color='#33383b')
    return key


def button_two(w=18,d=12,h=17):
    return s3d.group('button_two',key_solid(w=w,d=d,h=h))


def button_three(w=17,d=12,h=17):
    return s3d.group('button_three',key_solid(w=w,d=d,h=h))


def button_four(w=17,d=12,h=18):
    return s3d.group('button_four',key_solid(w=w,d=d,h=h))


def button_five(w=18,d=12,h=18):
    return s3d.group('button_five',key_solid(w=w,d=d,h=h))


def button_six(w=17,d=12,h=18):
    return s3d.group('button_six',key_solid(w=w,d=d,h=h))


def button_seven(w=17,d=12,h=17):
    return s3d.group('button_seven',key_solid(w=w,d=d,h=h))


def button_eight(w=18,d=12,h=17):
    return s3d.group('button_eight',key_solid(w=w,d=d,h=h))


def button_nine(w=17,d=12,h=17):
    return s3d.group('button_nine',key_solid(w=w,d=d,h=h))


def button_ten(w=18,d=12,h=17):
    return s3d.group('button_ten',key_solid(w=w,d=d,h=h))


def button_eleven(w=18,d=12,h=18):
    return s3d.group('button_eleven',key_solid(w=w,d=d,h=h))


def button_twelve(w=18,d=12,h=17):
    return s3d.group('button_twelve',key_solid(w=w,d=d,h=h))


def button_thirteen(w=17,d=12,h=17):
    return s3d.group('button_thirteen',key_solid(w=w,d=d,h=h))


def button_fourteen(w=17,d=12,h=18):
    return s3d.group('button_fourteen',key_solid(w=w,d=d,h=h))


def button_fifteen(w=17,d=12,h=17):
    return s3d.group('button_fifteen',key_solid(w=w,d=d,h=h))
