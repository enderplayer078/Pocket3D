import sand3d as s3d


def takeaway_cup():
    body = s3d.at(cup_body(), x=0.5, y=-0.6)
    cap = s3d.at(lid(), x=-0.3, y=-0.6, z=102)
    return s3d.assembly("takeaway_cup", body, cap)


def cup_body(base_d=53, top_d=78, h=105, wall=1, floor=7):
    b = base_d / 2
    r = top_d / 2
    slope = (r-b)/h
    cup = s3d.revolve("paper_cup", s3d.poly([(b,0),(r,h),(r-wall,h),(b+slope*(floor+wall)-wall,floor+wall),(0,floor+wall),(0,floor),(b+slope*floor-wall,floor),(b-wall,0)]))
    s3d.material(cup, kind="plastic", color="#c6ad86", roughness=0.8)
    return s3d.group("cup_body", cup)


def lid(d=85, top_d=73, recess_d=56, h=15, lip_h=5, shoulder_z=7, recess_z=11, wall=1):
    r = d/2
    t = top_d/2
    c = recess_d/2
    cap = s3d.revolve("lid_skin", s3d.poly([(r-wall,0),(r,wall),(r,lip_h-wall),(r-wall,lip_h),(t+wall,shoulder_z),(t,h-wall),(t-wall,h),(c+wall,h),(c,recess_z),(0,recess_z),(0,recess_z-wall),(c-wall,recess_z-wall),(c,h-wall),(t-wall,h-wall),(t,shoulder_z),(r-wall,lip_h-wall),(r-wall,0)]))
    s3d.material(cap, kind="plastic", color="#242424", roughness=0.4)
    return s3d.group("lid", cap)
