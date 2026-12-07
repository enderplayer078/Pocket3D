import sand3d as s3d
import math


def mesh_gate():
    frame = s3d.at(frame_a01(), x=17, y=-24, z=0)
    door = s3d.at(door_a01(), x=25.5, y=-25.5, z=175)
    s3d.joint('joint_sm_door_a01_joint_00', door, on=s3d.local(frame, x=23, y=-598, z=935), kind='revolute', axis='+Z', range=(-90,0))
    return s3d.assembly('mesh_gate', frame, door)


def frame_a01(w=150, d=1396, h=1700, post=50, foot=11):
    feet = s3d.at(s3d.box('footplates', w=w, d=w, h=foot), on=s3d.grid(nx=1, ny=2, py=d-w))
    posts = s3d.at(s3d.box('uprights', w=post, d=post, h=h-foot), on=s3d.grid(nx=1, ny=2, py=1250), z=foot)
    result = s3d.group('frame', feet, posts)
    s3d.material(result, kind='painted_metal', color='#777b78')
    return result


def door_a01(w=40, d=1199, h=1520, rail=35, low=629, high=855, pitch=39.2, wire=4, mesh_x=1.5, brace=25, patch_d=265):
    solids=[]
    sides=s3d.at(s3d.box('stiles', w=w, d=rail, h=h), on=s3d.grid(nx=1, ny=2, py=d-rail), x=-10)
    solids.append(sides)
    for level in (0, low, high, h-rail):
        solids.append(s3d.at(s3d.box('rail', w=rail, d=d, h=rail), x=-10, z=level))
    vertical=s3d.at(s3d.cylinder('vertical_mesh', d=wire, h=h-rail), on=s3d.grid(nx=1, ny=30, py=pitch), x=mesh_x, z=rail/2)
    solids.append(vertical)
    horizontal=s3d.cylinder('horizontal_mesh', d=wire, h=d-rail)
    horizontal=s3d.at(horizontal, on=s3d.grid(nx=1, ny=39, py=38, on=s3d.local(solids[1], x=mesh_x+10, y=d/2-rail/2, z=h/2, rx=90)))
    solids.append(horizontal)
    lower=diagonal_brace(depth=d-rail, rise=low, width=brace)
    upper=diagonal_brace(depth=d-rail, rise=high-h+rail, width=brace)
    solids.append(s3d.at(lower, x=-12, y=-(d-rail)/2, z=rail/2))
    solids.append(s3d.at(upper, x=-12, y=-(d-rail)/2, z=h-rail/2))
    solids.append(s3d.at(s3d.box('lock_patch', w=5, d=patch_d, h=high-low), x=5, y=(d-patch_d)/2, z=low))
    lock=s3d.at(lock_a01(), x=33.5, y=550.5, z=743)
    result=s3d.group('door', solids, lock)
    s3d.joint('joint_sm_lock_a01_joint_00', lock, on=s3d.local(result, x=23.5, y=481.5, z=760), kind='prismatic', axis='+Y', range=(-40,0))
    s3d.material(result, kind='painted_metal', color='#777b78')
    return result

def diagonal_brace(depth, rise, width):
    beam=s3d.box('diagonal_brace', w=width, d=width, h=math.hypot(depth,rise))
    return s3d.at(beam, rx=-math.degrees(math.atan2(depth,rise)))


def lock_a01(w=32, d=156, h=34, bolt=12):
    rod=s3d.at(s3d.box('sliding_bolt', w=bolt, d=d, h=bolt), x=-w/2+bolt/2, z=(h-bolt)/2)
    grip=s3d.at(s3d.box('bolt_grip', w=w, d=bolt, h=h), y=-d/2+bolt/2)
    result=s3d.group('lock', rod, grip)
    s3d.material(result, kind='steel', color='#777777')
    return result
