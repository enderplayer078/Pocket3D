import sand3d as s3d


def dented_can():
    body = s3d.at(can_body(), x=0, y=0, z=0.2)
    top = s3d.at(lid(), x=-0.5, y=0, z=109.6)
    return s3d.assembly("dented_can", body, top)


def can_body(w=70, h=110, bottom=64, recess=7, crease_x=10, crease_y=20, shift=-0.5):
    points = [(-w/2,0),(-32,-12),(-17,-27),(7,-w/2),(14,-32),(27,-19),(34,-5),(w/2,4),(28,18),(23,22),(crease_x,crease_y),(-3,24),(-17,23),(-27,18)]
    sections = []
    for z, pinch, radius in [(0,0,bottom/2),(6,0,bottom/2+2),(17,0.1,w/2),(40,0.75,w/2),(64,1,w/2),(84,0.65,w/2),(97,0.1,w/2),(104,0,w/2),(h,0,bottom/2)]:
        pts = []
        for x,y in points:
            round_y = (1 if y>=0 else -1) * max(0, (w/2)**2-x*x)**(1/2)
            blend = pinch if y>=0 else pinch*min(1,z/64)
            if x == crease_x:
                y += abs(z-64)/recess*pinch
            pts.append((x*radius/(w/2), ((1-blend)*round_y+blend*y)*radius/(w/2)+shift))
        sections.append(s3d.at(s3d.spline(pts, closed=True), z=z))
    solid = s3d.loft("wall", *sections)
    bowl = s3d.at(s3d.sphere("bottom_recess", d=180), z=-180+recess)
    solid = s3d.cut(solid, bowl)
    s3d.material(solid, "aluminium", color="#d9d9d9")
    return s3d.group("can_body", solid)


def lid(w=65, d=66, h=5, rim=1.3, plate_h=0.6):
    plate = s3d.extrude("lid_plate", s3d.ellipse(w=w-rim, d=d-rim), h=plate_h)
    flange = s3d.tube("rim_flange", d=w, d_in=w-rim*2, h=h-rim)
    lip = s3d.at(s3d.torus("rolled_lip", d=w-rim, d_wire=rim), z=h-rim-plate_h/2)
    rivet = s3d.cylinder("rivet", d=3, h=2)
    solid = s3d.join(plate, flange, lip, rivet)
    s3d.material(solid, "aluminium", color="#d9d9d9")
    tab = s3d.at(pull_tab(), x=-0.5, y=-3, z=1.5)
    return s3d.group("lid", solid, tab)


def pull_tab(w=13, d=25, h=1.2, wall=2):
    tab = s3d.extrude("tab", s3d.rect(w=w, d=d, r=wall*2), h=h)
    tab = s3d.hole(tab, d=w-wall*2, on=(0, d/4))
    tab = s3d.hole(tab, d=w-wall*2, on=(0, -d/4))
    s3d.material(tab, "aluminium", color="#b3b5b6")
    return s3d.group("pull_tab", tab)
