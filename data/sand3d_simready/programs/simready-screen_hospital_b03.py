import sand3d as s3d
import math


def curtain_enclosure():
    rail = s3d.at(overhead_rail(), x=1597, z=2973)
    arm = s3d.at(arm_curtain(), x=1597, y=-1560, z=47)
    span = s3d.at(span_curtain(), x=3110, y=-740, z=47)
    gathered = s3d.at(gathered_curtain(), x=365, y=1547, z=47)
    return s3d.assembly('curtain_enclosure', rail, arm, span, gathered)


def overhead_rail(w=3140, d=3092, rod=36, corner=180, suspension=462, cable=14):
    x0=-w/2
    x1=w/2-rod/2
    y=d/2
    rail=s3d.wire('rail_arm',path=[(x0,-y,rod/2),(x1-corner,-y,rod/2)],d=rod)
    bend=s3d.at(s3d.wire('rail_bend',path=s3d.arc(center=(x1-corner,-y+corner),r=corner,start=-90,end=0),d=rod),z=rod/2)
    span=s3d.wire('rail_span',path=[(x1,-y+corner,rod/2),(x1,y-corner,rod/2)],d=rod)
    bend_image=s3d.transform(s3d.copy(bend),mirror='y')
    arm_image=s3d.transform(s3d.copy(rail),mirror='y')
    s3d.join(rail,bend,span,bend_image,arm_image)
    cables=s3d.at(s3d.cylinder('suspension',d=cable,h=suspension),on=s3d.grid(nx=1,ny=2,py=d-corner),x=x1-corner/2,z=rod/2)
    s3d.material(rail,kind='chrome',color='#a8aaa9')
    for cable_ob in cables:
        s3d.material(cable_ob,kind='steel',color='#a8aaa9')
    return s3d.group('overhead_rail',rail,cables)


def arm_curtain(w=3100, h=2905, t=16, pitch=290, amplitude=18, end_amp=65, center_y=8):
    a=amplitude
    p=pitch
    x=-w/2
    pts=[(x,-a), (x+p/2,a), (x+p,-a), (x+p*1.5,a), (x+p*2,-a), (x+p*2.5,a), (x+p*3,-a), (x+p*3.5,a), (x+p*4,-a), (x+p*4.5,a), (x+p*5,-a), (x+p*5.5,a), (x+p*6,-a), (x+p*6.5,a), (x+p*7,-a), (x+p*7.5,a), (x+p*8,-a), (x+p*8.5,a), (w/2-450,-end_amp), (w/2-290,end_amp), (w/2-140,a), (w/2, a)]
    cloth=s3d.extrude('pleated_arm', s3d.stroke(s3d.spline(pts), t=t), h=h)
    cloth=s3d.at(cloth,y=center_y)
    s3d.material(cloth, kind='fabric', color='#b7b3aa')
    return s3d.group('arm_curtain', cloth)


def span_curtain(d=1615, h=2905, t=16, offset=25):
    pts=[(offset,-d/2), (60,-660), (0,-500), (10,-410), (-8,-338), (50,-215), (5,-48), (47,94), (5,234), (26,374), (29,569), (8,748), (26,d/2)]
    cloth=s3d.extrude('pleated_span', s3d.stroke(s3d.spline(pts), t=t), h=h)
    s3d.material(cloth, kind='fabric', color='#b7b3aa')
    return s3d.group('span_curtain', cloth)


def gathered_curtain(w=530, d=210, h=2905, t=15, waist=1750, waist_w=400, bottom_w=475, band_h=40, bottom_shift=-26, waist_shift=-53, top_shift=8):
    sections=[]
    for z,width,shift in [(0,bottom_w,bottom_shift),(waist,waist_w,waist_shift),(h,w,top_shift)]:
        a=d/2
        pts=[(-width/2,0),(-width*3/8,a),(-width/4,0),(-width/8,-a),(0,0),(width/8,a),(width/4,0),(width*3/8,-a),(width/2,0)]
        sections.append(s3d.at(s3d.stroke(s3d.spline(pts), t=t),x=shift,z=z))
    cloth=s3d.loft('gathered_folds', *sections)
    band=s3d.at(s3d.shell(s3d.extrude('tie_band', s3d.ellipse(w=waist_w+t,d=d+t),h=band_h),t=t,open='top bottom'),x=waist_shift,z=waist-band_h/2)
    s3d.material(cloth, kind='fabric', color='#b7b3aa')
    s3d.material(band, kind='fabric', color='#99958d')
    return s3d.group('gathered_curtain',cloth,band)
