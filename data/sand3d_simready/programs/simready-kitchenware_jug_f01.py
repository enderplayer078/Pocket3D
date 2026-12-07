import sand3d as s3d


def pitcher():
    vessel = s3d.at(belly(), y=-6, z=6)
    neck = s3d.at(mouth(), y=-6, z=126)
    base = s3d.at(foot(), y=-6, z=0.8)
    handle = s3d.at(strap_handle(), x=2, y=37, z=96)
    return s3d.assembly('pitcher', vessel, neck, base, handle)


def belly(r=71.6, wall=4, h=124, bottom_r=44, neck_r=43):
    outline = s3d.poly([(0,0), (bottom_r,0), (bottom_r,7), s3d.spline([(bottom_r,7),(61,27),(70,47),(r,64),(68,86),(58,108),(neck_r,h)]), (neck_r-wall,h), s3d.spline([(neck_r-wall,h),(54,108),(64,86),(r-wall,64),(66,47),(57,27),(bottom_r-wall,8)]), (0,0)])
    ob = s3d.revolve('rounded_vessel', outline)
    s3d.material(ob, 'ceramic', color='#c5b49c')
    return s3d.group('belly_group', ob)


def mouth(r=43, wall=4, h=41.5, lip=27):
    outer = s3d.loft('neck_outer', s3d.at(mouth_outline(r=r, lip=0), z=0), s3d.at(mouth_outline(r=r, lip=lip), z=h))
    inner = s3d.loft('neck_inner', s3d.at(mouth_outline(r=r-wall, lip=0), z=-1), s3d.at(mouth_outline(r=r-wall, lip=lip-wall/2), z=h+1))
    ob = s3d.cut(outer, inner)
    s3d.material(ob, 'ceramic', color='#c5b49c')
    return s3d.group('mouth_group', ob)


def mouth_outline(r, lip):
    return s3d.poly([(r,0), s3d.arc(center=(0,0), r=r, start=0, end=225), s3d.spline([(-r/2**0.5,-r/2**0.5),(-r/3,-r-lip/4),(0,-r-lip),(r/3,-r-lip/4),(r/2**0.5,-r/2**0.5)]), s3d.arc(center=(0,0), r=r, start=315, end=360)])


def foot(r=48, h=12.9, wall=4):
    ob = s3d.revolve('foot_ring', s3d.poly([(r-wall,0),(r-1,0),(r,2),(r,h/2),(r-2,h),(r-wall,h),(r-wall,wall),(0,wall),(0,0)]))
    s3d.material(ob, 'ceramic', color='#c5b49c')
    return s3d.group('foot_group', ob)


def strap_handle(w=19, t=4, h=62, reach=39):
    path = s3d.spline([(0,0,h),(0,reach/2,h-2),(0,reach-2,h-10),(0,reach,h-22),(0,reach-5,h-36),(0,21,10),(0,18,0)])
    ob = s3d.sweep('strap', s3d.rect(w=w,d=t), path=path)
    s3d.material(ob, 'ceramic', color='#c5b49c')
    return s3d.group('strap_handle_group', ob)
