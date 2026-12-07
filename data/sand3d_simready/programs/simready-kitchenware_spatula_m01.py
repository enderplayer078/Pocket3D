import sand3d as s3d


def spatula():
    main = s3d.at(stem(), y=3, z=0.3)
    return s3d.assembly("spatula", main)


def stem(w=11, d=160, h=10.5, thin=2.4):
    metal = s3d.body("stem", plan=[(-d/2,w),(d/2,w)], top=[(-d/2,h), (d/2-25,thin), (d/2,thin)], bottom=[(-d/2,h-4),(d/2-25,0),(d/2,0.5)], n=8)
    s3d.material(metal, "brushed_steel", color="#a7aaac")
    handle = s3d.at(grip(), y=-123.75, z=-0.3)
    head = s3d.at(blade(), x=0.6, y=120, z=0.2)
    return s3d.group("stem_group", metal, handle, head)


def grip(dia=18.87, length=93.5, edge=1.5):
    handle = s3d.cylinder("grip", d=dia, h=length)
    handle = s3d.fillet(handle, r=edge, edges="all")
    handle = s3d.at(handle, y=length/2, z=dia/2, rx=90)
    s3d.material(handle, "plastic", color="#303235", roughness=0.65)
    return s3d.group("grip_group", handle)


def blade(w=75.43, d=90, t=1.6, neck=11, shoulder=40, rise=6.5, slot_length=55, slot_width=10.8, pitch=21.6):
    outline = s3d.poly([(-neck/2,-d/2),(neck/2,-d/2),s3d.spline([(neck/2,-d/2),(shoulder/2,-d/2+8),(w/2,d/2-4)]),(w/2,d/2),(-w/2,d/2),(-w/2,d/2-4),s3d.spline([(-w/2,d/2-4),(-shoulder/2,-d/2+8),(-neck/2,-d/2)])])
    plate = s3d.extrude("blade", outline, h=t)
    tool = s3d.extrude("slots", s3d.slot(l=slot_length,d=slot_width), h=t*3)
    tools = s3d.at(tool, on=s3d.grid(nx=2,px=pitch), y=-2, z=-t, rz=90)
    plate = s3d.cut(plate, tools)
    plate = s3d.at(plate, rx=rise, z=5.1)
    s3d.material(plate, "brushed_steel", color="#a7aaac")
    return s3d.group("blade_group", plate)
