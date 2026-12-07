import sand3d as s3d
import math


def curtain_rail():
    rail = s3d.at(overhead_rail(), x=435, y=1078, z=2973)
    a = s3d.at(gathered_curtain(), x=-1145, y=-105, z=46.5)
    b = s3d.at(folded_curtain(), x=1948, y=-149, z=44.5)
    return s3d.assembly('curtain_rail', rail, a, b)


def overhead_rail(w=3092, d=3176, h=526, diameter=36, radius=180, skew=82):
    path = s3d.poly([(-w/2-skew/2,-d/2),(-w/2+skew/2,d/2-radius),s3d.tangent_arc(to=(-w/2+skew/2+radius,d/2)),(w/2+skew/2-radius,d/2),s3d.tangent_arc(to=(w/2+skew/2,d/2-radius)),(w/2-skew/2,-d/2)])
    rail = s3d.at(s3d.wire('rail', path=path, d=diameter),z=diameter/2)
    stems = []
    for x,y in [(-1437,1515),(1515,1438)]:
        stems.append(s3d.at(s3d.cylinder('suspension',d=13,h=h-diameter/2),x=x,y=y,z=diameter/2))
    s3d.material(rail,kind='chrome',color='#999b9c')
    for stem in stems:
        s3d.material(stem,kind='steel',color='#999b9c')
    return s3d.group('overhead_rail',rail,stems)


def gathered_curtain(w=240,d=480,h=2910,t=15,folds=12):
    lobes=[]
    for i in range(folds):
        y=(i/(folds-1)-0.5)*d
        x=(-1)**i*w/4
        height=h-(i%3)*7
        lobe=s3d.loft('fold',s3d.station(z=0,w=w/2,d=d/5,x=x,y=y),s3d.station(z=h*0.6,w=w/2,d=d/5,x=x*0.8,y=y*0.83),s3d.station(z=height,w=w/2,d=d/5,x=x*0.8,y=y))
        lobe=s3d.shell(lobe,t=t,open='start end')
        s3d.material(lobe,kind='fabric',color='#a6a39c')
        lobes.append(lobe)
    wrap=s3d.shell(s3d.extrude('tie',s3d.ellipse(w=w,d=d*0.85),h=t*2),t=t,open='top bottom')
    wrap=s3d.at(wrap,z=h*0.6)
    s3d.material(wrap,kind='fabric',color='#96938b')
    return s3d.group('gathered_curtain',lobes,wrap)


def folded_curtain(w=250,d=510,h=2910,t=15,folds=12):
    lobes=[]
    for i in range(folds):
        y=(i/(folds-1)-0.5)*d
        x=(-1)**i*w/4
        height=h-(i%3)*7
        lobe=s3d.loft('fold',s3d.station(z=0,w=w/2,d=d/5,x=x,y=y),s3d.station(z=height,w=w/2,d=d/5,x=x*0.85,y=y*0.97))
        lobe=s3d.shell(lobe,t=t,open='start end')
        s3d.material(lobe,kind='fabric',color='#a6a39c')
        lobes.append(lobe)
    return s3d.group('folded_curtain',lobes)
