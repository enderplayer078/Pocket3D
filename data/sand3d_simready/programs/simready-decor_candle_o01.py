import sand3d as s3d


def candleholder():
    base = s3d.at(holder(), y=-4)
    wax = s3d.at(candle(), y=-5, z=46)
    handle = s3d.at(ribbon_handle(), y=73, z=1)
    return s3d.assembly("candleholder", base, wax, handle)


def holder(t=1.5):
    foot = s3d.revolve("foot", s3d.poly([(52,0),(40,8),(25,14),(23,26),(0,26),(0,17),(22,13),(37,7),(49,0)]))
    dish = s3d.revolve("dish", s3d.stroke(s3d.spline([(23,26),(37,28),(52,32),(63,37),(67,42)]), t=t))
    socket = s3d.revolve("socket", s3d.stroke(s3d.spline([(34,28),(29,32),(27,43),(30,53),(22,51)]), t=t))
    metal = s3d.join(foot, dish, socket)
    s3d.material(metal, "brass", color="#9b783c")
    return s3d.group("holder", metal)


def candle(h=134, bottom_d=45, waist_d=38, top_d=40, recess=5, edge=1.2, wick_h=23):
    wax = s3d.loft("wax", s3d.station(z=0,w=bottom_d,d=bottom_d), s3d.station(z=43,w=42,d=42,y=-1), s3d.station(z=100,w=waist_d,d=waist_d), s3d.station(z=h,w=top_d,d=top_d,y=1))
    wax = s3d.pocket(wax, s3d.circle(d=top_d-edge*2), depth=recess, on=wax.face("end"))
    wick = s3d.wire("wick", s3d.spline([(0,0,h-recess),(0,0,h+10),(0,3,h-recess+wick_h)]), d=1.4)
    s3d.material(wax,"plastic",color="#eee3bd")
    s3d.material(wick,"fabric",color="#332d22")
    return s3d.group("candle",wax,wick)


def ribbon_handle(w=9,t=1.5):
    path = s3d.spline([(-28,2),(-28,10),(-22,15),(7,21),(21,29),(29,43),(25,53),(15,58),(7,55),(-8,41),(-14,36)])
    ribbon = s3d.extrude("ribbon",s3d.stroke(path,t=t),h=w,both=True)
    ribbon = s3d.at(ribbon,rx=90,rz=90)
    s3d.material(ribbon,"brass",color="#9b783c")
    return s3d.group("ribbon_handle",ribbon)
