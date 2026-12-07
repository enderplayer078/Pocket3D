import sand3d as s3d


def bowed_bracket():
    base = s3d.at(web(), z=3.7)
    wall = s3d.at(outer_wall(), z=0.7)
    boss = s3d.at(end_boss(), x=-43, y=0, z=0.7)
    other = s3d.at(opposite_boss(), x=46, y=2, z=0.7)
    return s3d.assembly('bowed_bracket', base, wall, boss, other)


def web(w=114,d=23,h=2):
    ob=s3d.extrude('web',web_outline(w=w,d=d),h=h)
    ob=s3d.hole(ob,d=6.5,on=[(-43,0),(46,2)])
    s3d.material(ob,'aluminium',color='#e6e6e6')
    return s3d.group('web',ob)

def small_recesses():
    return [s3d.poly([(-23,-6),(-7,-7),(-5,-6),(-5,-3),(-8,-1),(-21,-3)],fillet=1),s3d.poly([(-25,7),(-26,5),(-23,0),(-21,-1),(-10,0),(-8,1),(-10,6),(-13,8)],fillet=1)]


def outer_wall(w=114,d=23,h=8,t=2):
    ob=s3d.extrude('ribbed_frame',web_outline(w=w,d=d),h=h)
    profiles=small_recesses()+end_recesses()
    profiles.append(s3d.poly([(-5,13),(-5,8),s3d.arc(center=(7.5,8),r=12.5,start=180,end=360),(20,13)]))
    for profile in profiles:
        upper=s3d.at(s3d.extrude('upper_recess',profile,h=h),z=(h+t)/2)
        lower=s3d.at(s3d.extrude('lower_recess',profile,h=h),z=-(h+t)/2)
        ob=s3d.cut(ob,upper,lower)
    ob=s3d.hole(ob,d=6.5,on=[(-43,0),(46,2)])
    railpath=s3d.spline([(-w/2,-4),(-27,-10),(2,-d/2),(30,-9),(w/2,-4)])
    rail=s3d.at(s3d.extrude('outer_rim',s3d.stroke(railpath,t=1.2),h=h+1.3),z=-0.65)
    ob=s3d.join(ob,rail)
    for x,y in [(-35,10),(-23,-2),(-6,-1),(-10,8),(24,8)]:
        post=s3d.at(s3d.cylinder('rib_junction',d=t*2,h=h),x=x,y=y)
        ob=s3d.join(ob,post)
    s3d.material(ob,'aluminium',color='#e6e6e6')
    return s3d.group('outer_wall',ob)


def end_boss(d=12,h=8,bore=6.5):
    ob=s3d.tube('end_boss',d=d,d_in=bore,h=h)
    s3d.material(ob,'aluminium',color='#e6e6e6')
    return s3d.group('end_boss',ob)

def end_recesses():
    return [s3d.poly([(-39,-4),(-26,-6),(-24,-3),(-31,8),(-34,9),(-39,4),(-37,0)],fillet=1),s3d.poly([(24,-6),(35,-4),(37,-1),(35,5),(31,8),(26,8),(23,5),(20,0),(20,-4)],fillet=1)]


def opposite_boss(d=12,h=8,bore=6.5):
    ob=s3d.tube('opposite_boss',d=d,d_in=bore,h=h)
    s3d.material(ob,'aluminium',color='#e6e6e6')
    return s3d.group('opposite_boss',ob)

def web_outline(w=114,d=23,r=6,shoulder=37):
    return s3d.poly([(-w/2,-4),s3d.spline([(-27,-10),(2,-d/2),(30,-9),(w/2,-4)]),(w/2,0),(51,0),s3d.arc(center=(46,2),r=r,start=-20,end=100),(shoulder,7),(31,11),(21,10),(20,7),(-r,7),(-7,10),(-36,11),(-shoulder,8),(-40,5),(-44,5),s3d.arc(center=(-43,0),r=r,start=100,end=210),(-51,-3),(-51,0),(-54,1),(-w/2,-1)])
