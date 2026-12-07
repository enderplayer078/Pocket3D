import sand3d as s3d


def bar():
    placed = s3d.at(solid_bar(), x=0, y=0, z=0)
    return s3d.assembly("bar", placed)


def solid_bar(w=86.33, d=14.5, h=12.5, r=0.8):
    body = s3d.box("bar_stock", w=w, d=d, h=h)
    body = s3d.fillet(body, r=r)
    s3d.material(body, kind="steel", color="#808080", roughness=0.7)
    return s3d.group("solid_bar", body)
