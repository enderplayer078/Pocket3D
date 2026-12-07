import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(h=154):
    body = s3d.loft("body",
        s3d.station(z=0, w=27, d=53),
        s3d.station(z=8, w=45, d=79),
        s3d.station(z=21, w=55, d=91),
        s3d.station(z=30, w=56, d=93),
        s3d.station(z=49, w=48, d=82),
        s3d.station(z=67, w=40, d=70),
        s3d.station(z=79, w=39, d=68),
        s3d.station(z=95, w=42, d=75),
        s3d.station(z=114, w=54, d=90),
        s3d.station(z=132, w=58, d=81),
        s3d.station(z=142, w=57, d=69),
        s3d.station(z=h, w=54, d=54))
    s3d.material(body, "plastic", color="#e8ecee")
    lid = s3d.at(cap(), z=h-1)
    return s3d.group("bottle_body", body, lid)


def cap(d=54, h=27.6, rim=1, top_d=51, shoulder=19):
    lid = s3d.loft("cap", s3d.station(z=0, w=d, d=d), s3d.station(z=shoulder, w=d, d=d), s3d.station(z=h-rim, w=top_d, d=top_d), s3d.station(z=h, w=top_d, d=top_d))
    s3d.fillet(lid, r=rim/2, edges="end")
    s3d.material(lid, "plastic", color="#d9dce0")
    return s3d.group("cap", lid)