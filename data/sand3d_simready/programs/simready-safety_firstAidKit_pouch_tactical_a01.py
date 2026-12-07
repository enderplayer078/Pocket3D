import sand3d as s3d


def briefcase():
    body = s3d.at(bag_body(), x=-5, y=-5)
    band = s3d.at(wrap_band(), x=-5, y=-5, z=54.5)
    zip_strip = s3d.at(closure(), x=-5, y=-8, z=10)
    handle = s3d.at(carry_handle(), x=-6, y=18, z=119)
    tabs = s3d.at(hanging_tabs(), x=-5, y=-8, z=1.5)
    return s3d.assembly('briefcase', body, band, zip_strip, handle, tabs)


def bag_body(w=180, d=94, h=125, corner=7, pinch=4, channel=40, piping=1.4):
    sections = []
    for z, width, depth in [(0,160,73),(4,174,85),(14,w,d),(43,w,d-2),(64,w-2,d-5),(100,w,d),(115,176,85),(h,157,64)]:
        profile = body_outline(w=width, d=depth, corner=corner, pinch=pinch)
        sections.append(s3d.at(profile, y=1, z=z))
    body = s3d.loft('padded_body', *sections)
    groove_profile = s3d.poly([(-w/2,h-15),(-w/2+10,h-9),(-w/4,h-5),(w/6,h-2),(w/2-20,h-6),(w/2,h-15),(w/2,h+channel),(-w/2,h+channel)], fillet=2)
    tool = s3d.at(s3d.extrude('channel', groove_profile, h=channel), y=30, rx=90)
    body = s3d.cut(body, tool)
    s3d.material(body, 'fabric', color='#343b40')
    welts = []
    for side in [-1,1]:
        y = side*(d/2-corner-2)
        path = s3d.spline([(-w/2+2*corner,y,corner),(-w/2+corner,y,2*corner),(-w/2+corner,y,h-2*corner),(-w/2+2*corner,y,h-corner),(w/2-2*corner,y,h-corner),(w/2-corner,y,h-2*corner),(w/2-corner,y,2*corner),(w/2-2*corner,y,corner)], loop=True)
        welt = s3d.wire('panel_welt', path=path, d=piping)
        s3d.material(welt, 'fabric', color='#292f33')
        welts.append(welt)
    return s3d.group('bag_body', body, *welts)


def body_outline(w, d, corner, pinch):
    return s3d.spline([(-w/2+corner,-d/2+corner), (-w/4,-d/2+corner/2), (0,-d/2), (w/4,-d/2+corner/2), (w/2-corner,-d/2+corner), (w/2,-d/2+2*corner), (w/2-pinch,0), (w/2,d/2-2*corner), (w/2-corner,d/2-corner*1.5), (w/4,d/2-corner), (0,d/2-corner/2), (-w/4,d/2-corner/2), (-w/2+corner,d/2-corner), (-w/2,d/2-corner*1.5), (-w/2+pinch,0), (-w/2,-d/2+2*corner)], closed=True)


def wrap_band(w=182, d=94, h=17, t=1.5, r=4, buckle_w=13, buckle_h=20):
    profile = s3d.poly([(-90,-30),(-87,-38),(0,-42),(70,-39),(81,-32),(78,28),(70,37),(0,46),(-30,49),(-65,48),(-90,38)], fillet=r)
    band = s3d.extrude('wrap_band', profile, h=h)
    tool = s3d.extrude('inside', s3d.offset(profile, t=-t), h=h+2*t)
    band = s3d.cut(band, s3d.at(tool, z=-t))
    s3d.material(band, 'fabric', color='#24292d')
    buckle = s3d.extrude('buckle', s3d.rect(w=buckle_w, d=buckle_h, r=t), h=t)
    buckle = s3d.pocket(buckle, s3d.rect(w=buckle_w-2*t, d=buckle_h-2*t, r=t/2))
    buckle = s3d.at(buckle, x=-30, y=49, z=h/2, rx=90)
    s3d.material(buckle, 'steel', color='#777d80')
    return s3d.group('wrap_band', band, buckle)


def closure(w=170, d=5, h=112, r=12, t=1.2):
    path = s3d.spline([(-w/2,0,0),(-w/2,0,h/2),(-w/2,0,h-r),(-w/2+r,0,h),(0,0,h),(w/2-r,0,h),(w/2,0,h-r),(w/2,0,h/2),(w/2,0,0)])
    strip = s3d.sweep('zipper', s3d.rect(w=t, d=d), path=path)
    s3d.material(strip, 'rubber', color='#222629')
    borders = []
    for side in [-1,1]:
        edge = s3d.at(s3d.wire('closure_border', path=path, d=t), y=side*d/2)
        s3d.material(edge, 'fabric', color='#343b40')
        borders.append(edge)
    return s3d.group('closure', strip, *borders)


def carry_handle(w=66, d=15, h=20, t=2.5):
    path = s3d.spline([(-w/2,0,0),(-w/3,0,h/4),(-w/6,0,h-t),(w/6,0,h-t),(w/3,0,h/4),(w/2,0,0)], tangents=((1,0,0),(1,0,0)))
    handle = s3d.sweep('handle', s3d.rect(w=t, d=d), path=path)
    s3d.material(handle, 'leather', color='#292d30')
    return s3d.group('carry_handle', handle)


def hanging_tabs(w=183, d=6, h=59, t=1.5, length=17, grip_w=14, grip_t=3):
    tab = s3d.at(s3d.box('pull', w=t, d=d, h=length), x=-w/2+3, z=h-length)
    other = s3d.at(s3d.box('long_pull', w=t, d=d, h=length*1.4), x=w/2-4, z=0)
    link = s3d.wire('pull_link', path=[(w/2-4,0,length*1.4),(w/2-8,0,length*2)], d=t)
    path = s3d.spline([(w/2-6,18,27),(w/2+7,18,45),(w/2+8,18,70),(w/2+6,18,90),(w/2-5,18,107)])
    grip = s3d.sweep('end_grip', s3d.rect(w=grip_t, d=grip_w, r=t/2), path=path)
    s3d.material(tab, 'steel', color='#767b7d')
    s3d.material(other, 'steel', color='#767b7d')
    s3d.material(link, 'steel', color='#767b7d')
    s3d.material(grip, 'leather', color='#292d30')
    return s3d.group('hanging_tabs', tab, other, link, grip)
