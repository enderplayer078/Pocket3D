import sand3d as s3d


def spatula():
    head = s3d.at(slotted_head(), y=82.8, z=0.2)
    shaft = s3d.at(handle_shaft(), y=-30, z=1.2)
    return s3d.assembly("spatula", head, shaft)


def slotted_head(w=79.8, d=102, t=2, corner=6, pitch=13.3, slot_w=5.5, reach=39, bridge=5, stagger=16, tilt=4.5):
    blade = s3d.extrude("blade", s3d.rect(w=w, d=d, r=corner), h=t)
    for x, middle, count in [(pitch*2, -stagger, 2), (pitch, 0, 2), (0, stagger, 1)]:
        for a, b in [(-reach, middle-bridge/2), (middle+bridge/2, reach)]:
            tool = slot_tool(w=slot_w, length=b-a, height=t*3)
            tools = s3d.at(tool, on=s3d.grid(nx=count, px=x*2), y=(a+b)/2, z=-t)
            blade = s3d.cut(blade, tools)
    blade = s3d.at(blade, rx=tilt, z=(d/2)*0.07846)
    s3d.material(blade, "steel", color="#999b9c", roughness=0.32)
    return s3d.group("slotted_head_group", blade)


def slot_tool(w, length, height):
    return s3d.extrude("slot", s3d.rect(w=w, d=length, r=w/2), h=height)


def handle_shaft(w=19, d=125, h=3):
    solid = s3d.box("handle_shaft", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#999b9c", roughness=0.32)
    grip = s3d.at(flat_grip(), y=-120.9, z=1.6)
    return s3d.group("handle_shaft_group", solid, grip)


def flat_grip(w=22, d=121.4, h=6.2, r=2):
    solid = s3d.box("flat_grip", w=w, d=d, h=h)
    solid = s3d.fillet(solid, r=r)
    s3d.material(solid, "steel", color="#999b9c", roughness=0.32)
    return s3d.group("flat_grip_group", solid)
