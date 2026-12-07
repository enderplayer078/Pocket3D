import sand3d as s3d


def spoon():
    base = s3d.at(bowl(), y=0, z=0)
    return s3d.assembly("spoon", base)


def bowl(w=35.6, rise=13.4, wall=3.8):
    sections = [(4,7.5,5.5,9),(10,12,3.5,8),(16,24,1,8),(24,w,0,9),(32,w,0.8,10),(42,31,3.8,12),(51,22,7.8,13),(56,13,10.5,rise),(59,0,rise,rise)]
    plan = [(y,width) for y,width,b,t in sections]
    outer = s3d.body("bowl", plan=plan, top=[(y,t) for y,width,b,t in sections], bottom=[(y,b) for y,width,b,t in sections], n=2)
    inner = s3d.body("hollow", plan=[(y,max(width,wall)*1.8) for y,width,b,t in sections], top=rise*3, bottom=[(y,b+wall) for y,width,b,t in sections], n=2)
    outer = s3d.cut(outer, inner)
    s3d.material(outer, "steel", color="#e6e6e6", roughness=0.25)
    stem = s3d.at(handle(), x=0, y=0, z=0)
    return s3d.group("bowl_group", outer, stem)


def handle(w=12.4, thickness=4, end=-92.94, neck=8):
    plan=[(end,0.5),(-91,8),(-87,11),(-76,w),(-60,11),(-40,8.5),(-20,6.8),(0,7),(neck,10)]
    bottom=[(end,1.8),(-88,0.1),(-76,1),(-40,4),(-15,7),(0,6),(neck,4)]
    stem=s3d.body("handle", plan=plan, bottom=bottom, top=[(y,z+thickness) for y,z in bottom], n=2.8)
    s3d.material(stem, "steel", color="#a5a5a5", roughness=0.25)
    return s3d.group("handle_group", stem)
