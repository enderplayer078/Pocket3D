import sand3d as s3d


def canister():
    body = s3d.at(container(), y=-1)
    closure = s3d.at(neck(), y=-1, z=120)
    return s3d.assembly("canister", body, closure)


def container(w=39.5, d=78, h=119.5, r=8, lip=2.5, lip_h=2.4):
    body = s3d.extrude("body", s3d.rect(w=w, d=d, r=r), h=h)
    bottom = s3d.extrude("bottom_seam", s3d.rect(w=w+lip, d=d+1, r=r), h=lip_h)
    top = s3d.at(s3d.extrude("top_seam", s3d.rect(w=w+lip, d=d+1, r=r), h=lip_h), z=h-lip_h/4)
    top = s3d.pocket(top, s3d.rect(w=w+lip-2, d=d-1, r=r-1), depth=lip_h/2, on=top.face("top"))
    body = s3d.join(body, bottom, top)
    body = s3d.pocket(body, s3d.rect(w=w+lip-2, d=d-1, r=r-1), depth=lip_h, on=body.face("bottom"))
    s3d.material(body, kind="aluminium", color="#969a9c")
    return s3d.group("container_group", body)


def neck(d=27, h=10, collar_h=2, stem_d=23):
    base = s3d.cylinder("base_collar", d=d, h=collar_h)
    stem = s3d.at(s3d.cylinder("neck_stem", d=stem_d, h=h-collar_h/2), z=collar_h/2)
    collar = s3d.at(s3d.cylinder("upper_collar", d=d-1, h=collar_h), z=collar_h*2)
    solid = s3d.join(base, stem, collar)
    s3d.material(solid, kind="aluminium", color="#969a9c")
    cap_placed = s3d.at(cap(), z=7)
    return s3d.group("neck_group", solid, cap_placed)


def cap(d=25.5, h=16.3, edge_r=0.8):
    solid = s3d.cylinder("cap", d=d, h=h)
    solid = s3d.fillet(solid, r=edge_r, edges="top")
    s3d.material(solid, kind="plastic", color="#303335", roughness=0.65)
    return s3d.group("cap_group", solid)
