import sand3d as s3d


def oval_dish():
    body = s3d.at(dish_body(), x=0.4, y=-0.2)
    return s3d.assembly("oval_dish", body)


def dish_body(w=62.0, d=135.0, h=21.0, shift=25.0, edge=0.8, recess=0.6):
    body = s3d.loft("body", s3d.station(z=0, w=w, d=d, y=-shift/2, n=2.3), s3d.station(z=h, w=w, d=d, y=shift/2, n=2.3))
    s3d.fillet(body, r=edge, edges="start end")
    s3d.pocket(body, s3d.ellipse(w=w-6*edge, d=d-10*edge), depth=recess, on=body.face("end"))
    s3d.material(body, kind="ceramic", color="#e6e6e6")
    return s3d.group("dish_body", body)
