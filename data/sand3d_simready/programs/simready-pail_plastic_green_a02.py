import sand3d as s3d


def bucket():
    body = s3d.at(bucket_body(), y=2)
    return s3d.assembly("bucket", body)


def bucket_body(h=200, bottom_r=75, shoulder_r=82, inner_bottom=71, inner_top=77, floor=4, shoulder_z=161, band_r=90, band_t=2, upper_z=180, lip_r=85, neck_r=82, inner_lip=81, mount_x=89, mount_z=174, mount_d=12, mount_l=7):
    profile = [(0,0),(bottom_r-floor,0),(bottom_r,floor),(shoulder_r,shoulder_z),(band_r,shoulder_z),(band_r,shoulder_z+band_t),(shoulder_r,shoulder_z+band_t),(shoulder_r,upper_z-band_t),(band_r,upper_z-band_t),(band_r,upper_z),(shoulder_r,upper_z+band_t),(neck_r,h-band_t),(lip_r,h-band_t),(lip_r,h),(inner_lip,h),(inner_lip,h-13),(inner_top,h-17),(inner_bottom,floor*2),(inner_bottom-floor,floor),(0,floor)]
    wall = s3d.revolve("bucket_shell", profile=profile)
    s3d.material(wall, "plastic", color="#555b60")
    boss = s3d.at(s3d.cylinder("mount", d=mount_d, h=mount_l), x=mount_x, z=mount_z, ry=90)
    other = s3d.transform(s3d.copy(boss), mirror="x")
    s3d.material(boss, "plastic", color="#555b60")
    s3d.material(other, "plastic", color="#555b60")
    parent = s3d.group("bucket_body", wall, boss, other)
    handle = s3d.at(wire_handle(), z=80)
    s3d.joint("joint_sm_handle_a02_joint_00", handle, s3d.local(parent, x=0, y=0, z=174), kind="revolute", axis="+X", range=(-255, 0))
    return s3d.group("bucket_body_group", parent, handle)


def wire_handle(span=94, drop=90, pivot_h=94, wire_d=3, cap_d=15, cap_l=6):
    path = s3d.spline([(-span,0,pivot_h),(-90,-30,pivot_h-30),(-67,-71,pivot_h-71),(0,-drop,pivot_h-drop),(67,-71,pivot_h-71),(90,-30,pivot_h-30),(span,0,pivot_h)])
    bail = s3d.wire("bail", path=path, d=wire_d)
    cap = s3d.at(s3d.cylinder("pivot_cap", d=cap_d, h=cap_l), x=span-cap_l/2, z=pivot_h, ry=90)
    twin = s3d.transform(s3d.copy(cap), mirror="x")
    s3d.material(bail, "steel", color="#8b8d8e")
    s3d.material(cap, "plastic", color="#555b60")
    s3d.material(twin, "plastic", color="#555b60")
    return s3d.group("wire_handle", bail, cap, twin)
