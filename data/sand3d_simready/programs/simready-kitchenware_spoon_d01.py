import sand3d as s3d


def spoon():
    b = s3d.at(bowl(), y=26, z=0.2)
    h = s3d.at(handle(), y=-65, z=0.2)
    return s3d.assembly('spoon', b, h)


def bowl(w=43, d=58.4, h=26.2, t=1.1):
    sections = []
    for y, width, base, rise in [(-3.2,9,2.5,0.2),(3,24,1.4,2),(13,40,0,6),(24,w,0.8,8),(34,40,4.8,7),(42,33,10.5,5.5),(51,20,19.5,2.5),(55.2,1,h-t,0.1)]:
        p = s3d.poly([(-width/2,base+rise),s3d.spline([(-width/4,base+rise/4),(0,base),(width/4,base+rise/4),(width/2,base+rise)]),(width/2,base+rise+t),s3d.spline([(width/4,base+rise/4+t),(0,base+t),(-width/4,base+rise/4+t),(-width/2,base+rise+t)])])
        sections.append(s3d.at(p, y=y-26, rx=90))
    ob = s3d.loft('bowl', *sections)
    s3d.material(ob, 'steel', color='#e6e6e6')
    return s3d.group('bowl_group', ob)


def handle(w=16, d=128, t=1.6):
    sections=[]
    for pos, width, height in [(-64,1,1.5),(-60,12,1.2),(-48,15,1.1),(-32,w,1.3),(-16,w,1.4),(0,14.5,1.5),(16,13,1.6),(32,10.5,1.8),(48,8,2.5),(64,9,3)]:
        sections.append(s3d.station(z=pos,w=width,d=t,y=-height))
    ob = s3d.at(s3d.loft('handle', *sections), rx=-90)
    s3d.material(ob, 'steel', color='#e6e6e6')
    return s3d.group('handle_group', ob)