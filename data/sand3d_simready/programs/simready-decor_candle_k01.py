import sand3d as s3d


def candle():
    body = s3d.at(wax_body(), x=0, y=0, z=0)
    return s3d.assembly('candle', body)


def wax_body(w=53, d=59, h=113, bowl_d=44, bowl_depth=8, recess_h=4, turn=90):
    body = s3d.loft('wax', s3d.station(z=0,w=w-4,d=d-4,y=3,n=2.3), s3d.station(z=3,w=w,d=d,y=3,n=2.3), s3d.station(z=9,w=w,d=57,y=1,n=2.3), s3d.station(z=33,w=47,d=44,y=1,n=1.8), s3d.station(z=50,w=47,d=44,y=2,n=1.8), s3d.station(z=64,w=44,d=44,x=1,y=2,n=1.8), s3d.station(z=77,w=43,d=43,x=1,y=2), s3d.station(z=95,w=43,d=41,x=1,y=1), s3d.station(z=108,w=44,d=45,x=-1), s3d.station(z=h,w=43,d=44,x=-1))
    body = s3d.fillet(body,r=1,edges='end')
    body = s3d.at(body,rz=turn)
    bowl = s3d.at(s3d.sphere('bowl',d=bowl_d),x=1,z=h-bowl_depth)
    recess = s3d.scale(s3d.sphere('underside',d=d),s=(1,w/d,recess_h*2/d))
    recess = s3d.at(recess,z=-recess_h)
    body = s3d.cut(body,bowl,recess)
    s3d.material(body,'plastic',color='#e8d9b8',roughness=0.65)
    thread = s3d.at(wick(h=24),x=-1,y=1,z=h-bowl_depth-2)
    return s3d.group('wax_body',body,thread)


def wick(d=1.8,h=22):
    thread = s3d.wire('wick',path=s3d.spline([(0,0,0),(0,0,h*0.4),(-1,-2,h*0.8),(-0.5,-2,h)]),d=d)
    s3d.material(thread,'rubber',color='#302a23',roughness=0.9)
    return s3d.group('wick',thread)
