import sand3d as s3d


def spoon():
    placed = s3d.at(spoon_body(), y=-31.54, z=0.3)
    return s3d.assembly("spoon", placed)


def spoon_body(w=38.9, d=224.5, h=13.39, cy=31.54, floor=7.2, rim=3):
    plan = [(-d/2, 0.1), (-d/2+1,6), (-d/2+5, 10.5), (-31+cy, 11.5), (6+cy,20), (19+cy,28), (30+cy,35), (45+cy,w), (67+cy,32), (73+cy,25), (77+cy,19), (d/2,0.1)]
    top = [(-d/2,9), (6+cy,h), (d/2,h)]
    bottom = [(-d/2,0), (-9+cy,2), (48+cy,0), (d/2,7)]
    body = s3d.body("spoon", plan=plan, top=top, bottom=bottom, n=2.6)
    bowl_plan = [(y, width-rim) for y,width in plan if y >= 19+cy and y <= 73+cy]
    bowl_plan = [(9+cy,0.1)] + bowl_plan + [(77+cy,0.1)]
    scoop = s3d.body("hollow", plan=bowl_plan, top=h*2, bottom=floor, n=2)
    body = s3d.cut(body, scoop)
    s3d.material(body, kind="steel", color="#e6e6e6", roughness=0.3)
    return s3d.group("spoon_body", body)
