import sand3d as s3d


def dough_ring():
    body = s3d.at(ring_body(), x=0.5, y=1.6, z=0.2)
    return s3d.assembly("dough_ring", body)


def ring_body(w=97.3, d=109.9, h=31.9, base_w=76, base_d=90, low=3, crown=12, shoulder=21, high=28, top_w=49, top_d=31, shift=-24, hole_w=21, hole_d=31, hole_x=-4, hole_y=4, fold_d=36, roundness=1.8):
    body = s3d.loft("dough", s3d.station(z=1.5, w=base_w, d=base_d, n=roundness), s3d.station(z=low, w=90, d=104, n=roundness), s3d.station(z=6, w=94, d=107, n=roundness), s3d.station(z=crown, w=w, d=d, n=roundness), s3d.station(z=shoulder, w=92, d=100, y=-low, n=roundness), s3d.station(z=24, w=86, d=86, y=-6), s3d.station(z=high, w=70, d=53, y=shift+low*2), s3d.station(z=h, w=top_w, d=top_d, y=shift))
    opening = s3d.loft("opening", s3d.station(z=-low, w=hole_w+low*2, d=hole_d+low*2, x=hole_x, y=hole_y), s3d.station(z=crown, w=hole_w, d=hole_d, x=hole_x, y=hole_y), s3d.station(z=shoulder, w=hole_w+low*2, d=hole_d+low*3, x=hole_x, y=hole_y), s3d.station(z=h+low, w=hole_w*2, d=hole_d*2, x=hole_x, y=hole_y))
    fold = s3d.at(s3d.scale(s3d.sphere("lip_trough", d=fold_d), s=(1, 1, 0.4)), x=-20, y=27, z=22)
    body = s3d.cut(body, opening, fold)
    body = s3d.dent(body, points=[(-fold_d, hole_d, crown), (-top_d, hole_y, crown*2)], r=shoulder, depth=low)
    s3d.material(body, kind="plastic", color="#b99560", roughness=0.85)
    return s3d.group("ring_body", body)
