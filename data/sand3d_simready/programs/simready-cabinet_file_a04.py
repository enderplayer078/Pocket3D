import sand3d as s3d


def cabinet():
    body = s3d.at(body_01(), x=-1)
    first = s3d.at(door_01(), x=177.5, y=-204, z=23)
    second = s3d.at(door_02(), x=177.5, y=204, z=23)
    s3d.joint('joint_door_01_joint_00', first, on=s3d.local(body, x=181, y=-406, z=1007), kind='revolute', axis='+Z', range=(-90, 0))
    s3d.joint('joint_door_02_joint_00', second, on=s3d.local(body, x=181, y=406, z=1007), kind='revolute', axis='+Z', range=(0, 90))
    return s3d.assembly('cabinet', body, first, second)


def body_01(w=372, d=825.9, h=2000, t=14, r=42, shelf_pitch=320, shelf_base=350):
    outer = s3d.extrude('carcass', s3d.rect(w=d, d=h, r=r), h=w)
    outer = s3d.at(outer, x=-w/2, z=h/2, rx=90, rz=90)
    cavity = s3d.at(s3d.box('interior', w=w, d=d-2*t, h=h-2*t), x=t, z=t)
    outer = s3d.cut(outer, cavity)
    shelves = s3d.at(s3d.box('shelf', w=w-t, d=d-2*t+2, h=t), x=t/2, z=shelf_base)
    for level in range(1, 5):
        shelf = s3d.at(s3d.copy(shelves), z=shelf_base+shelf_pitch*level)
        outer = s3d.join(outer, shelf)
    outer = s3d.join(outer, shelves)
    s3d.material(outer, 'painted_metal', color='#b9b9b5')
    return s3d.group('body_01', outer)


def door_01(w=19, d=406, h=1967):
    panel = s3d.box('door', w=w, d=d, h=h)
    panel = s3d.fillet(panel, r=2)
    s3d.material(panel, 'painted_metal', color='#b9b9b5')
    return s3d.group('door_01', panel)


def door_02(w=19, d=406, h=1967):
    panel = s3d.box('door', w=w, d=d, h=h)
    panel = s3d.fillet(panel, r=2)
    s3d.material(panel, 'painted_metal', color='#b9b9b5')
    return s3d.group('door_02', panel)
