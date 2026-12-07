import sand3d as s3d


def folding_screen():
    core = s3d.at(screen_core(), x=-6, y=-353, z=76)
    a = s3d.at(core_caster(), x=-250, y=-627.5, z=15)
    b = s3d.at(core_outer_caster(), x=292.5, y=-627.5, z=15)
    end = s3d.at(end_panel(), x=-6, y=-1055, z=76)
    ext = s3d.at(extension_panel(), x=-6, y=353.5, z=74)
    s3d.joint('joint_wheelBase_03_joint_00', a, s3d.local(core, x=-271, y=-274, z=0), kind='continuous', axis='+Z')
    s3d.joint('joint_wheelBase_02_joint_00', b, s3d.local(core, x=272, y=-274, z=0), kind='continuous', axis='+Z')
    s3d.joint('joint_screenLeaf_01_joint_00', end, s3d.local(core, x=38, y=-355, z=-76), axis='+Z', range=(-14.5,179))
    s3d.joint('joint_screenLeaf_03_joint_00', ext, s3d.local(core, x=6, y=353, z=-76), axis='+Z', range=(-14.5,179))
    return s3d.assembly('folding_screen', core, a, b, end, ext)


def screen_core(w=570, d=705, h=1805, foot_y=-274):
    solids = panel_solids(w=w, d=d, h=h, foot_y=foot_y)
    return s3d.group('screen_core', *solids)


def panel_solids(w, d, h, foot_y, t=11, r=18, rise=102, bar=29, post=33, post_h=828):
    panel = s3d.at(s3d.extrude('panel', s3d.rect(w=h-rise, d=d, r=r), h=t), x=17, z=(h+rise)/2, ry=90)
    foot = s3d.at(s3d.box('foot', w=w, d=bar, h=bar), y=foot_y, z=21)
    upright = s3d.at(s3d.box('upright', w=post, d=bar, h=post_h), y=foot_y, z=21)
    s3d.join(foot, upright)
    s3d.material(panel, 'plastic', color='#deded8')
    s3d.material(foot, 'aluminium', color='#92989b')
    return panel, foot


def core_caster(w=88, d=35, h=61):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(core_roller(), x=-7, y=1, z=-17)
    s3d.joint('joint_wheel_03_joint_00', wheel, s3d.local(solid,x=-8,y=0.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('core_caster', solid, wheel)


def caster_solid(w, d, h, bore=66):
    solid = s3d.box('fork',w=w,d=d,h=h)
    s3d.hole(solid,d=bore,on=s3d.local(solid,x=-8,y=0,z=21,rx=90))
    s3d.material(solid,'painted_metal',color='#777c80')
    return solid


def core_roller(w=74,d=49,h=76):
    return s3d.group('core_roller', roller_solid(w=w,d=d,h=h))


def roller_solid(w,d,h):
    solid = s3d.cylinder('tire',d=w,h=d)
    s3d.fillet(solid,r=5)
    solid = s3d.at(solid,y=d/2,z=h/2,rx=90)
    s3d.material(solid,'rubber',color='#34383b')
    return solid


def core_outer_caster(w=89,d=35,h=61):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(core_outer_roller(),x=-8,y=1,z=-17)
    s3d.joint('joint_wheel_02_joint_00',wheel,s3d.local(solid,x=-7.5,y=0.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('core_outer_caster',solid,wheel)


def core_outer_roller(w=73,d=49,h=76):
    return s3d.group('core_outer_roller',roller_solid(w=w,d=d,h=h))


def end_panel(w=570,d=705,h=1805,foot_y=-293):
    solids = panel_solids(w=w,d=d,h=h,foot_y=foot_y)
    a = s3d.at(end_caster(),x=298.5,y=-294.5,z=-61)
    b = s3d.at(end_outer_caster(),x=-243.5,y=-294.5,z=-61)
    s3d.joint('joint_wheelBase_01_joint_00',a,s3d.local(solids[1],x=272,y=0,z=-21),kind='continuous',axis='+Z')
    s3d.joint('joint_wheelBase_08_joint_00',b,s3d.local(solids[1],x=-271,y=0,z=-21),kind='continuous',axis='+Z')
    return s3d.group('end_panel',*solids,a,b)


def end_caster(w=89,d=33,h=63):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(end_roller(),x=-7,y=2,z=-17)
    s3d.joint('joint_wheel_01_joint_00',wheel,s3d.local(solid,x=-7.5,y=1.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('end_caster',solid,wheel)


def end_roller(w=75,d=49,h=76):
    return s3d.group('end_roller',roller_solid(w=w,d=d,h=h))


def end_outer_caster(w=89,d=33,h=63):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(end_outer_roller(),x=-7.5,y=2,z=-17)
    s3d.joint('joint_wheel_08_joint_00',wheel,s3d.local(solid,x=-8.5,y=1.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('end_outer_caster',solid,wheel)


def end_outer_roller(w=74,d=49,h=76):
    return s3d.group('end_outer_roller',roller_solid(w=w,d=d,h=h))


def extension_panel(w=570,d=705,h=1805,foot_y=164.5):
    solids = panel_solids(w=w,d=d,h=h,foot_y=foot_y)
    end = s3d.at(terminal_panel(),y=701,z=2)
    a = s3d.at(extension_caster(),x=298.5,y=164,z=-59)
    b = s3d.at(extension_outer_caster(),x=-244,y=164,z=-59)
    s3d.joint('joint_screenLeaf_04_joint_00',end,s3d.local(solids[1],x=38,y=189,z=-97),axis='+Z',range=(-179,14.5))
    s3d.joint('joint_wheelBase_04_joint_00',a,s3d.local(solids[1],x=272,y=0,z=-21),kind='continuous',axis='+Z')
    s3d.joint('joint_wheelBase_05_joint_00',b,s3d.local(solids[1],x=-271,y=0,z=-21),kind='continuous',axis='+Z')
    return s3d.group('extension_panel',*solids,end,a,b)


def terminal_panel(w=570,d=705,h=1805,foot_y=97.5):
    solids = panel_solids(w=w,d=d,h=h,foot_y=foot_y)
    a = s3d.at(terminal_caster(),x=298.5,y=96,z=-61)
    b = s3d.at(terminal_outer_caster(),x=-244.5,y=96,z=-61)
    s3d.joint('joint_wheelBase_06_joint_00',a,s3d.local(solids[1],x=272,y=0,z=-21),kind='continuous',axis='+Z')
    s3d.joint('joint_wheelBase_07_joint_00',b,s3d.local(solids[1],x=-271,y=0,z=-21),kind='continuous',axis='+Z')
    return s3d.group('terminal_panel',*solids,a,b)


def terminal_caster(w=89,d=33,h=63):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(terminal_roller(),x=-6.5,y=1,z=-16)
    s3d.joint('joint_wheel_06_joint_00',wheel,s3d.local(solid,x=-7.5,y=1.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('terminal_caster',solid,wheel)


def terminal_roller(w=76,d=49,h=75):
    return s3d.group('terminal_roller',roller_solid(w=w,d=d,h=h))


def terminal_outer_caster(w=87,d=33,h=63):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(terminal_outer_roller(),x=-6.5,y=1,z=-16)
    s3d.joint('joint_wheel_07_joint_00',wheel,s3d.local(solid,x=-7.5,y=1.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('terminal_outer_caster',solid,wheel)


def terminal_outer_roller(w=74,d=49,h=75):
    return s3d.group('terminal_outer_roller',roller_solid(w=w,d=d,h=h))


def extension_caster(w=89,d=35,h=61):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(extension_roller(),x=-8,y=1,z=-17)
    s3d.joint('joint_wheel_04_joint_00',wheel,s3d.local(solid,x=-7.5,y=0.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('extension_caster',solid,wheel)


def extension_roller(w=75,d=49,h=76):
    return s3d.group('extension_roller',roller_solid(w=w,d=d,h=h))


def extension_outer_caster(w=88,d=35,h=61):
    solid = caster_solid(w=w,d=d,h=h)
    wheel = s3d.at(extension_outer_roller(),x=-7,y=1,z=-17)
    s3d.joint('joint_wheel_05_joint_00',wheel,s3d.local(solid,x=-8,y=0.5,z=21),kind='continuous',axis='+Y')
    return s3d.group('extension_outer_caster',solid,wheel)


def extension_outer_roller(w=74,d=49,h=76):
    return s3d.group('extension_outer_roller',roller_solid(w=w,d=d,h=h))