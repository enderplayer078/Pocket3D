import sand3d as s3d


def pliers():
    base = s3d.at(handle_02(), x=0, y=0, z=0)
    moving = s3d.at(handle_01(), x=0, y=0, z=0)
    s3d.joint("joint_handle_01_joint_00", moving, s3d.local(base, x=9, y=111, z=13), kind="revolute", axis="+Z", range=(-50, 0))
    return s3d.assembly("pliers", base, moving)


def handle_02(t=7, z=5.3, neck=29, inside=16, tip=-35, jaw_y=140, r=3):
    outline = [(inside,0),(neck,0),(neck,98),s3d.spline([(neck,98),(20,114),(-1,122)]),(-r,125),(-18,128),(tip+r,jaw_y+r),(tip,jaw_y),(tip,jaw_y-r),(r,91),(11,76)]
    metal = s3d.at(s3d.extrude("fixed_shank", s3d.poly(outline), h=t), z=z)
    s3d.material(metal, "brushed_steel")
    cover = grip()
    return s3d.group("handle_02", metal, cover)


def grip(h=16, x=24, w=26, end=150, n=3):
    cover = s3d.loft("cover", s3d.station(z=-19,w=w+2,d=h,x=x,n=n), s3d.station(z=0,w=w,d=h,x=x,n=n), s3d.station(z=40,w=20,d=h,x=31,n=n), s3d.station(z=65,w=21,d=h,x=30,n=n), s3d.station(z=95,w=21,d=h,x=x+n,n=n), s3d.station(z=125,w=23,d=h,x=x,n=n), s3d.station(z=end-4,w=w-1,d=h,x=x+1,n=n), s3d.station(z=end,w=18,d=h-5,x=x+n,n=n))
    cover = s3d.at(cover, rx=90, z=8.8)
    cover = s3d.split(cover, s3d.local(cover, x=x, y=12, rx=90, rz=30), keep="above")
    s3d.material(cover, "rubber", color="#30363b")
    return cover


def handle_01(t=9, z=4, end_x=-30, end_y=148, rim=3):
    outline = [(-22,0),(-8,0),(-8,30),(-2,51),(22,106),s3d.spline([(22,106),(25,122),(14,141),(6,145),(end_x,end_y)]),(end_x-rim,end_y-5),(-18,138),(-4,128),(2,120),(-18,83),(-22,69)]
    metal = s3d.at(s3d.extrude("slotted_shank", s3d.poly(outline), h=t), z=z)
    slot = s3d.at(s3d.extrude("adjustment_slot", s3d.slot(l=49,d=11), h=t+z), x=-2, y=89, rz=61)
    metal = s3d.cut(metal, slot)
    clearance = s3d.at(s3d.box("fork_clearance", w=80,d=100,h=3.4), y=45,z=7)
    metal = s3d.cut(metal, clearance)
    s3d.material(metal, "brushed_steel")
    cover = s3d.transform(grip(), mirror="x", x=7)
    return s3d.group("handle_01", metal, cover)
