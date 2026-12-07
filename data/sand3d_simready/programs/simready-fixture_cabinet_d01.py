import sand3d as s3d


def cabinet():
    case = s3d.at(cabinet_case(), x=172.5, y=63, z=0)
    return s3d.assembly("cabinet", case)


def cabinet_case(w=345, d=1144, h=763, t=16, back=8, divider=-192, shelf_low=250, shelf_high=490):
    case = s3d.box("case", w=w, d=d, h=h)
    cavity = s3d.at(s3d.box("interior", w=w, d=d-2*t, h=h-2*t), x=back, z=t)
    case = s3d.cut(case, cavity)
    partition = s3d.at(s3d.box("partition", w=w-back, d=t, h=h-t), x=back/2, y=divider, z=t/2)
    shelves = []
    for level in (shelf_low, shelf_high):
        shelves.append(s3d.at(s3d.box("shelf", w=w-back, d=d-t, h=t), x=back/2, z=level))
    case = s3d.join(case, partition, shelves)
    s3d.material(case, kind="painted_metal", color="#777974")
    middle = s3d.at(middle_door(), x=166, y=-1.5, z=2)
    end = s3d.at(end_door(), x=166, y=381.5, z=2)
    first = s3d.at(first_door(), x=166, y=-383, z=2)
    s3d.joint("joint_part_02_joint_00", middle, s3d.local(case, x=172.5, y=-187, z=382), kind="revolute", axis="+Z", range=(-90, 0))
    s3d.joint("joint_part_04_joint_00", end, s3d.local(case, x=172.5, y=567, z=382), kind="revolute", axis="+Z", range=(0, 90))
    s3d.joint("joint_part_01_joint_00", first, s3d.local(case, x=172.5, y=-566, z=382), kind="revolute", axis="+Z", range=(-90, 0))
    return s3d.group("cabinet_case", case, middle, end, first)


def middle_door(t=21, d=381, h=762, field=205, field_h=592, pull_y=146.5):
    door, handle = door_detail(t=t, d=d, h=h, field=field, field_h=field_h, pull_y=pull_y)
    return s3d.group("middle_door", door, handle)


def door_detail(t, d, h, field, field_h, pull_y, panel=6, front_depth=11, pull_d=13, pull_h=213, pull_z=38, stand=38, support_d=10, support_pitch=160):
    door = s3d.box("door_frame", w=t, d=d, h=h)
    tool = s3d.at(s3d.box("field_opening", w=t*2, d=field, h=field_h), z=(h-field_h)/2)
    door = s3d.cut(door, tool)
    panel_ob = s3d.at(s3d.box("panel", w=panel, d=field+2, h=field_h+2), x=t/2-front_depth-panel/2, z=(h-field_h)/2-1)
    door = s3d.join(door, panel_ob)
    s3d.material(door, kind="painted_metal", color="#777974")
    pull = s3d.at(s3d.cylinder("pull", d=pull_d, h=pull_h), x=t/2+stand, y=pull_y, z=pull_z)
    supports = []
    for level in (pull_z+(pull_h-support_pitch)/2, pull_z+(pull_h+support_pitch)/2):
        supports.append(s3d.at(s3d.cylinder("support", d=support_d, h=stand+support_d/2), x=t/2-1, y=pull_y, z=level, ry=90))
    pull = s3d.join(pull, supports)
    s3d.material(pull, kind="brushed_steel", color="#a3a5a1")
    return door, pull


def end_door(t=21, d=381, h=762, field=205, field_h=592, pull_y=-146.5):
    door, handle = door_detail(t=t, d=d, h=h, field=field, field_h=field_h, pull_y=pull_y)
    return s3d.group("end_door", door, handle)


def first_door(t=21, d=376, h=763, field=205, field_h=592, pull_y=146):
    door, handle = door_detail(t=t, d=d, h=h, field=field, field_h=field_h, pull_y=pull_y)
    return s3d.group("first_door", door, handle)
