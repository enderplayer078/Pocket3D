import sand3d as s3d


def bent_tube():
    main = s3d.at(flowing_tube(), x=0, y=0, z=0)
    return s3d.assembly("bent_tube", main)


def flowing_tube(diameter=16, wall=1.5, connection=27, start=-489, end=18, low=15, taper_start=-150, taper_mid=-70):
    pts = [(start,13,51),(-420,11,59),(-365,20,53),(-340,53,34),(-320,85,18),(-260,97,12),(-205,88,13),(taper_start,30,14),(-100,3,low),(end,0,low)]
    path = s3d.spline(pts)
    tube = s3d.sweep("run", s3d.circle(d=diameter), path=path)
    flare = tube_flare(diameter=diameter, connection=connection, start=taper_start, mid=taper_mid, end=end, low=low)
    tube = s3d.join(tube, flare)
    tube = s3d.shell(tube,t=wall,open="start end")
    s3d.material(tube, "steel", color="#858785")
    elbow = s3d.at(end_elbow(), x=end, y=0, z=0)
    return s3d.group("flowing_tube", tube, elbow)


def tube_flare(diameter, connection, start, mid, end, low):
    shape = s3d.loft("taper", s3d.station(z=start,w=diameter,d=diameter,x=-low,y=30), s3d.station(z=mid,w=(diameter+connection)/2,d=(diameter+connection)/2,x=-low), s3d.station(z=end,w=connection,d=connection,x=-low))
    return s3d.at(shape, ry=90)


def end_elbow(diameter=27, wall=1.5, length=23, rise=25, height=56, collar_d=30, collar_w=3):
    path = s3d.spline([(0,0,15),(length*0.7,0,15),(length,7,22),(length,rise,height-diameter/2)], tangents=((1,0,0),(0,1,1)))
    outer = s3d.sweep("elbow", s3d.circle(d=diameter), path=path)
    outer = s3d.shell(outer,t=wall,open="start end")
    collar = s3d.at(s3d.tube("collar",d=collar_d,d_in=diameter-wall*2,h=collar_w),z=15,ry=90)
    outer = s3d.join(outer,collar)
    s3d.material(outer,"steel",color="#858785")
    return s3d.group("end_elbow",outer)
