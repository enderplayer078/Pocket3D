import sand3d as s3d


def candle():
    body = s3d.at(wax_body(), x=0.7, y=-1.3, z=0.4)
    return s3d.assembly("candle", body)


def wax_body(w=72, d=79, h=75, floor=66, n=1.9):
    body = s3d.loft("wax", s3d.station(z=0.5, w=64, d=68), s3d.station(z=3, w=70, d=d-2, x=1), s3d.station(z=7, w=w-1, d=d, x=1), s3d.station(z=14, w=68, d=w, y=2), s3d.station(z=25, w=67, d=68, y=2), s3d.station(z=61, w=w, d=w+1, y=2, n=n), s3d.station(z=68, w=w, d=70, y=2, n=n), s3d.station(z=h-2, w=w-4, d=55, y=5), s3d.station(z=h+3, w=w-20, d=40, y=7))
    bowl = s3d.loft("melt", s3d.station(z=floor, w=2, d=2), s3d.station(z=floor+1.5, w=30, d=38), s3d.station(z=floor+4.5, w=44, d=60), s3d.station(z=h, w=68, d=95), s3d.station(z=h+5, w=100, d=110))
    bowl = s3d.at(bowl, x=-2, y=0, rz=24)
    body = s3d.cut(body, bowl)
    s3d.material(body, "plastic", color="#e8d9b5", roughness=0.6)
    thread = s3d.at(wick(), x=0, y=3.3, z=floor-5)
    return s3d.group("wax_body", body, thread)


def wick(w=5, d=5, h=12.5):
    strand = s3d.wire("wick_strand", path=[(-w/4, -d/4, 0), (-w/4, 0, h/2), (0, d/4, h*0.85), (-w/4, 0, h)], d=w/2)
    twin = s3d.wire("wick_twin", path=[(w/4, -d/4, 0), (w/3, 0, h/2), (w/4, d/4, h*0.85), (0, 0, h)], d=w/2)
    s3d.material(strand, "fabric", color="#453c30")
    s3d.material(twin, "fabric", color="#453c30")
    return s3d.group("wick", strand, twin)
