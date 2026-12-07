import sand3d as s3d


def tray():
    body = s3d.at(tray_body(), x=-2.364, y=4.343, z=0.15)
    return s3d.assembly("tray", body)


def tray_body(w=176.6, d=246, h=29.86, wall=2, base_w=128, corner=20, floor_h=7):
    delta = d-w
    outer = tray_loft("outer", [(0,base_w),(2,base_w+12),(5,147),(10,153),(19,157),(25,158),(27,162),(28,w),(h,w)], delta=delta, radius=corner)
    cavity = tray_loft("inside", [(wall,base_w-2),(3,base_w+6),(6,143),(12,151),(25,154),(h,160),(h+wall,160)], delta=delta, radius=corner-wall)
    body = s3d.cut(outer, cavity)
    floor = tray_loft("floor", [(wall/2,base_w),(wall,base_w-2),(5,112),(floor_h,102)], delta=delta, radius=corner-wall)
    body = s3d.join(body, floor)
    underside = tray_loft("underside", [(-wall,base_w),(0,base_w-4),(2,116),(5,102)], delta=delta, radius=corner-wall)
    body = s3d.cut(body, underside)
    s3d.material(body, "aluminium", color="#dedede", roughness=0.36)
    return s3d.group("tray_body", body)


def tray_loft(name, levels, delta, radius):
    sections = [s3d.at(s3d.rect(w=size, d=size+delta, r=radius), z=z) for z,size in levels]
    return s3d.loft(name, *sections)
