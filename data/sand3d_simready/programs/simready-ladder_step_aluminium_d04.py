import sand3d as s3d
import math


def stepladder():
    root = s3d.at(climbing_frame(), y=-173)
    fork = s3d.at(climbing_caster_fork(), x=-279, y=-610, z=31)
    other = s3d.at(climbing_caster_fork(wheel_name='joint_sm_wheel4_d04_joint_00'), x=279, y=-610, z=31)
    rear = s3d.at(rear_frame(), y=452.5)
    shelf = s3d.at(platform(), x=1, y=155, z=1814)
    braces = s3d.at(side_spreaders(), y=138.5, z=1499)
    s3d.joint('joint_sm_wheeljoint3_d04_joint_00', fork, on=s3d.local(root, x=-279, y=-437, z=121), kind='continuous', axis='+Z')
    s3d.joint('joint_sm_wheeljoint4_d04_joint_00', other, on=s3d.local(root, x=279, y=-437, z=121), kind='continuous', axis='+Z')
    s3d.joint('joint_sm_sideladder_d04_joint_00', rear, on=s3d.local(root, x=0, y=419, z=2215), axis='+X', range=(-15,0))
    s3d.joint('joint_sm_shelf_d04_joint_00', shelf, on=s3d.local(root, x=1, y=182, z=1834), axis='+X', range=(0,15))
    s3d.joint('joint_sm_spreaders_d04_joint_00', braces, on=s3d.local(root, x=0, y=64, z=1512), axis='+X', range=(-15,0))
    return s3d.assembly('stepladder', root, fork, other, rear, shelf, braces)


def climbing_frame(rail_w=40, rail_d=70, length=2670, pitch=450, bottom_y=-642, bottom_z=35, lean=20, step_w=450, step_d=80, step_h=25, first=223, rise=235, cap_w=494, cap_d=112, cap_h=12, count=7):
    rail = s3d.at(s3d.box('climbing rail', w=rail_w, d=rail_d, h=length), x=-pitch/2, y=bottom_y+173, z=bottom_z, rx=-lean)
    twin = s3d.transform(s3d.copy(rail), mirror='x')
    cosine = math.cos(math.radians(lean))
    middle = (first+(count-1)*rise/2-step_h/2-bottom_z)/cosine
    frames = s3d.grid(nx=1, ny=count, py=rise/cosine, on=s3d.local(rail, x=pitch/2, z=middle, rx=90))
    steps = s3d.at(s3d.box('step', w=step_w, d=step_d, h=step_h), on=frames, rx=lean-90)
    top = s3d.at(s3d.box('handhold cap', w=cap_w, d=cap_d, h=cap_h), y=455, z=2554)
    foot = s3d.at(s3d.box('foot cap', w=60, d=95, h=60), x=-pitch/2, y=bottom_y+173, z=0)
    image = s3d.transform(s3d.copy(foot), mirror='x')
    for ob in [rail,twin,steps,top,foot,image]:
        s3d.material(ob, 'aluminium', color='#a6aaac')
    return s3d.group('climbing_frame', rail,twin,steps,top,foot,image)


def climbing_caster_fork(w=51, d=33, h=90, wall=6, wheel_name='joint_sm_wheel3_d04_joint_00'):
    crown = s3d.at(s3d.box('fork crown', w=w, d=d, h=wall), z=h-wall)
    cheek = s3d.at(s3d.box('fork cheek', w=wall, d=d, h=h), x=(w-wall)/2)
    metal = s3d.join(crown, cheek, s3d.transform(s3d.copy(cheek), mirror='x'))
    s3d.material(metal, 'steel', color='#85898c')
    solid = s3d.group('fork metal', metal)
    wheel = s3d.at(climbing_wheel(), z=-31)
    s3d.joint(wheel_name, wheel, on=s3d.local(solid, x=0, y=0, z=14), kind='continuous', axis='+X')
    return s3d.group('climbing_caster_fork', solid, wheel)


def climbing_wheel(w=34, d=90):
    tire = s3d.at(s3d.cylinder('wheel', d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(tire, 'rubber', color='#414448')
    return s3d.group('climbing_wheel', tire)


def rear_frame(rail_w=26, rail_d=70, length=2240, pitch=450, lean=10, bottom_y=648, bottom_z=15, bar_z=226, bar_d=29):
    rail = s3d.at(s3d.box('rear rail', w=rail_w, d=rail_d, h=length), x=-pitch/2, y=bottom_y-452.5, z=bottom_z, rx=lean)
    twin = s3d.transform(s3d.copy(rail), mirror='x')
    bar = s3d.at(s3d.box('rear crossbar', w=pitch, d=bar_d, h=bar_d), y=609-452.5, z=bar_z-bar_d/2)
    foot = s3d.at(s3d.box('rear foot', w=50, d=95, h=45), x=-pitch/2, y=bottom_y-452.5)
    feet = s3d.transform(s3d.copy(foot), mirror='x')
    for ob in [rail,twin,bar,foot,feet]:
        s3d.material(ob, 'aluminium', color='#a6aaac')
    solid = s3d.group('rear rails', rail,twin,bar,foot,feet)
    rear_caster_fork_placed = s3d.at(rear_caster_fork(), x=-272, y=144.5, z=31)
    rear_caster_fork_image = s3d.at(rear_caster_fork(wheel_name='joint_sm_wheel2_d04_joint_00'), x=272, y=144.5, z=31)
    platform_supports_placed = s3d.at(platform_supports(), y=-210, z=1699)
    s3d.joint('joint_sm_wheeljoint1_d04_joint_00', rear_caster_fork_placed, on=s3d.local(solid, x=-272, y=144.5, z=122), kind='continuous', axis='+Z')
    s3d.joint('joint_sm_wheeljoint2_d04_joint_00', rear_caster_fork_image, on=s3d.local(solid, x=272, y=144.5, z=121), kind='continuous', axis='+Z')
    s3d.joint('joint_sm_shelf_spreaders_d04_joint_00', platform_supports_placed, on=s3d.local(solid, x=0, y=-110.5, z=1713), axis='+X', range=(-15,0))
    return s3d.group('rear_frame', solid, rear_caster_fork_placed, rear_caster_fork_image, platform_supports_placed)


def rear_caster_fork(w=50, d=33, h=90, wall=6, wheel_name='joint_sm_wheel1_d04_joint_00'):
    crown = s3d.at(s3d.box('fork crown', w=w, d=d, h=wall), z=h-wall)
    cheek = s3d.at(s3d.box('fork cheek', w=wall, d=d, h=h), x=(w-wall)/2)
    metal = s3d.join(crown, cheek, s3d.transform(s3d.copy(cheek), mirror='x'))
    s3d.material(metal, 'steel', color='#85898c')
    solid = s3d.group('fork metal', metal)
    rear_wheel_placed = s3d.at(rear_wheel(), z=-31)
    s3d.joint(wheel_name, rear_wheel_placed, on=s3d.local(solid, x=0, y=0, z=14), kind='continuous', axis='+X')
    return s3d.group('rear_caster_fork', solid, rear_wheel_placed)


def rear_wheel(w=33, d=90):
    tire = s3d.at(s3d.cylinder('wheel', d=d, h=w), x=-w/2, z=d/2, ry=90)
    s3d.material(tire, 'rubber', color='#414448')
    return s3d.group('rear_wheel', tire)


def platform_supports(w=424, d=227, h=142, t=5, band=24):
    profile = s3d.poly([(-d/2, h-band), (d/2-band,0), (d/2,0), (-d/2,h)])
    link = s3d.at(s3d.extrude('platform link', profile, h=t), x=-w/2, rx=90, rz=90)
    twin = s3d.transform(s3d.copy(link), mirror='x')
    s3d.material(link, 'steel', color='#93989b')
    s3d.material(twin, 'steel', color='#93989b')
    return s3d.group('platform_supports', link,twin)


def platform(w=414, d=380, h=43, t=3):
    solid = s3d.box('platform', w=w, d=d, h=h)
    solid = s3d.shell(solid, t=t, open='bottom')
    s3d.material(solid, 'aluminium', color='#9da1a4')
    return s3d.group('platform', solid)


def side_spreaders(w=498, d=523, h=26, t=3):
    brace = s3d.at(s3d.box('spreader', w=t, d=d, h=h), x=(w-t)/2)
    twin = s3d.transform(s3d.copy(brace), mirror='x')
    s3d.material(brace, 'steel', color='#8e9497')
    s3d.material(twin, 'steel', color='#8e9497')
    return s3d.group('side_spreaders', brace,twin)
