import sand3d as s3d


def kettle():
    root = s3d.at(kettle_body(), y=5, z=1)
    return s3d.assembly("kettle", root)


def kettle_body(radius=128.3, handle_r=68, handle_d=20, handle_z=144, lid_d=72, knob_d=30, spout_d=44, spout_l=64, tilt=55):
    profile = s3d.poly([(0,0),(122,0),s3d.spline([(128.3,2),(124,22),(117,54),(104.5,84),(78,109),(38.5,127),(0,133)])])
    body = s3d.revolve("body", profile)
    handle = s3d.wire("arch", s3d.arc(r=handle_r, start=-20, end=200), d=handle_d)
    handle = s3d.at(handle, rx=90, rz=90, y=6, z=handle_z)
    lid = s3d.at(s3d.cone("lid", d=lid_d, d2=lid_d-4, h=3), z=130)
    rim = s3d.at(s3d.torus("lid_rim", d=lid_d, d_wire=2), z=131)
    neck = s3d.at(s3d.cylinder("neck", d=10, h=8), z=132)
    knob = s3d.at(s3d.sphere("knob", d=knob_d), z=134)
    spout = s3d.at(s3d.cylinder("spout_tube", d=spout_d, h=spout_l), rx=tilt, y=-100, z=83)
    root = s3d.group("kettle_body", body, handle, lid, rim, neck, knob, spout)
    s3d.material(root, "brushed_steel", color="#b7bbc0")
    cap = s3d.at(spout_cap(), y=-152.4, z=119.7)
    s3d.joint("joint_sm_kitchenware_kettle_d01_spout_joint_00", cap, on=s3d.local(root, x=-2, y=-130, z=134), kind="revolute", axis="+X", range=(-45,0))
    return s3d.group("kettle_body_group", root, cap)


def spout_cap(d=44, t=4, tilt=55, tab_w=12, tab_h=12):
    disc = s3d.at(s3d.cylinder("cap", d=d, h=t), rx=tilt)
    ring = s3d.at(s3d.tube("cap_rim", d=d-4, d_in=d-10, h=2), z=t-1)
    ring = s3d.transform(ring, rx=tilt)
    centre = s3d.at(s3d.cylinder("cap_centre", d=16, h=2), z=t-1)
    centre = s3d.transform(centre, rx=tilt)
    tab = s3d.at(s3d.box("tab", w=tab_w, d=4, h=tab_h), y=d/2-2, z=-tab_h/2)
    tab = s3d.transform(tab, rx=tilt)
    cap = s3d.group("spout_cap", disc, ring, centre, tab)
    s3d.material(cap, "brushed_steel", color="#a9adb1")
    return cap
