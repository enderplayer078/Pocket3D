import sand3d as s3d


def spoon():
    bowl_placed = s3d.at(bowl(), y=35.5, z=0.3)
    handle_placed = s3d.at(handle(), y=-62.4, z=0.3)
    return s3d.assembly('spoon', bowl_placed, handle_placed)


def bowl(w=37.86, d=68, h=24, t=1.6, tilt=10, lip=0.6):
    outer = s3d.scale(s3d.sphere('bowl', d=w), s=(1,d/w,h/w))
    outer = s3d.split(outer, s3d.Frame(origin=(0,0,h/2)), keep='below')
    inner = s3d.scale(s3d.sphere('inside', d=w-t*2), s=(1,(d-t*2)/(w-t*2),h/(w-t*2)))
    inner = s3d.at(inner, z=t)
    outer = s3d.cut(outer, inner)
    outer = s3d.fillet(outer, r=lip)
    outer = s3d.transform(outer, rx=tilt, y=2, z=2)
    s3d.material(outer, 'steel', color='#e6e6e6', roughness=0.25)
    return s3d.group('bowl_group', outer)


def handle(w=22, d=138, h=20.5, t=2.6):
    sections = [(8,15,8,t),(0,10,12,t),(-20,8,17,t),(-55,9,19.2,t),(-85,11,17.8,t*1.3),(-105,18,13,t*1.6),(-118,w,7.5,t*1.8),(-130,1,1.5,t/2)]
    solid = s3d.loft('handle', *[s3d.station(z=-y, w=width, d=thick, y=height, n=3) for y,width,height,thick in sections])
    solid = s3d.at(solid, rx=90, y=62.4, z=-0.3)
    s3d.material(solid, 'steel', color='#b6b8ba', roughness=0.25)
    return s3d.group('handle_group', solid)
