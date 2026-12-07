import sand3d as s3d
import math

def kettle():
    root = s3d.at(kettle_body(), z=1)
    return s3d.assembly("kettle", root)

def kettle_body(band=19, arch_r=78, arch_t=15, arch_y=-20, arch_z=149, start=-25, end=215, lid_d=66, knob_d=32, stem_d=13, knob_h=6, neck_d=25, neck_h=40):
    # Measured radial section of the vessel, radius and height above its base.
    vessel_section = [(49,0),(80,23),(87,52),(85,77),(75,103),(58,121),(33,116)]
    profile = s3d.poly([(0,0),vessel_section[0],s3d.spline(vessel_section),(0,vessel_section[-1][1])])
    pot = s3d.at(s3d.revolve("vessel",profile),y=-2)
    inner_r = arch_r-arch_t
    outline = s3d.poly([(arch_y+arch_r*math.cos(math.radians(start)),arch_z+arch_r*math.sin(math.radians(start))),s3d.arc(center=(arch_y,arch_z),r=arch_r,start=start,end=end),(arch_y+inner_r*math.cos(math.radians(end)),arch_z+inner_r*math.sin(math.radians(end))),s3d.arc(center=(arch_y,arch_z),r=inner_r,start=end,end=start)])
    handle = s3d.at(s3d.extrude("handle",outline,h=band,both=True),rx=90,rz=90)
    lid_z = vessel_section[-1][1]
    knob_z = arch_z-stem_d
    lid = s3d.at(s3d.cylinder("lid",d=lid_d,h=2),y=-2,z=lid_z)
    stem = s3d.at(s3d.cylinder("stem",d=stem_d,h=knob_z-lid_z+2),y=-2,z=lid_z)
    knob = s3d.at(s3d.cylinder("knob",d=knob_d,h=knob_h),y=-2,z=knob_z)
    neck = s3d.at(s3d.tube("neck",d=neck_d,d_in=neck_d-4,h=neck_h),y=73,z=96,rx=-34)
    for ob in [pot,lid,stem,knob,neck]:
        s3d.material(ob,"brushed_steel",color="#b6b8ba")
    s3d.material(handle,"plastic",color="#282a2b")
    cover = s3d.at(spout_cover(),z=-1)
    root = s3d.group("kettle_body",pot,handle,lid,stem,knob,neck,cover)
    s3d.joint("joint_sm_kitchenware_kettle_l01_spout_joint_00",cover,on=s3d.local(root,0,46,174),kind="revolute",axis="-X",range=(-60,0))
    return root

def spout_cover(d=31,t=11,end_y=96,end_z=129,strap_w=11,rod_d=8):
    cap = s3d.at(s3d.cylinder("cover",d=d,h=t),y=end_y,z=end_z,rx=-34)
    # Measured side outline of the broad thumb end, in world Y and Z.
    lever_outline = [(34,184),(45,192),(55,173),(62,164),(58,159),(49,159),(44,175)]
    strip = s3d.at(s3d.extrude("lever",s3d.poly(lever_outline),h=strap_w,both=True),rx=90,rz=90)
    rod = s3d.wire("lever_rod",path=[(0,59,163),(0,94,141)],d=rod_d)
    for ob in [cap,strip,rod]:
        s3d.material(ob,"brushed_steel",color="#b6b8ba")
    return s3d.group("spout_cover",cap,strip,rod)