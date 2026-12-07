import sand3d as s3d
import math


def curtain_rail():
    r = s3d.at(rail(), x=1575, z=2967)
    b = s3d.at(broad_curtain(), x=1617, y=817, z=46)
    g = s3d.at(gathered_curtain(), x=525, y=-1564, z=46)
    return s3d.assembly('curtain_rail', r, b, g)


def rail(w=3150, d=3122, h=534, rod=36, bend=160, tip=14):
    path = s3d.poly([(-w/2,-(d-rod)/2),(w/2-bend,-(d-rod)/2),s3d.tangent_arc(to=(w/2-rod/2,-(d-rod)/2+bend)),(w/2-rod/2,(d-rod)/2-bend),s3d.tangent_arc(to=(w/2-bend,(d-rod)/2)),(-w/2,(d-rod)/2)])
    bar = s3d.wire('rail', path=path, d=rod)
    bar = s3d.at(bar, z=rod/2)
    a = s3d.at(s3d.cylinder('suspension', d=tip, h=h), x=w/2-bend/2, y=(d-rod)/2-bend/2)
    c = s3d.at(s3d.copy(a), y=-(d-rod)/2+bend/2)
    s3d.material(bar, 'chrome', color='#a5a5a5')
    s3d.material(a, 'chrome', color='#a5a5a5')
    s3d.material(c, 'chrome', color='#a5a5a5')
    return s3d.group('rail_group',bar,a,c)


def broad_curtain(w=3234, d=1552, h=2910, t=17, base=723, a=27, run=3120):
    p=s3d.spline([(20-w/2,base),(320-w/2,base),(477-w/2,base-a),(646-w/2,base+a/2),(775-w/2,base-a),(950-w/2,base+a/2),(1148-w/2,base-a),(1313-w/2,base+a),(1468-w/2,base-a),(1616-w/2,base+a/2),(1810-w/2,base-a/2),(1981-w/2,base-a/2),(2122-w/2,base+a),(2283-w/2,base-a),(2424-w/2,base+a),(2573-w/2,base-a),(2782-w/2,base+a),(2930-w/2,base-a*3),(run-w/2,base-a),(run-w/2-a,500),(run-w/2+a*3,400),(run-w/2-a*2,300),(run-w/2+a,160),(run-w/2,20),(run-w/2,-230),(run-w/2-a,-440),(run-w/2+a*2,-590),(run-w/2,-760)])
    sheet=s3d.extrude('folded_fabric',s3d.stroke(p,t=t),h=h)
    s3d.material(sheet,'fabric',color='#d0ccc2')
    return s3d.group('broad_curtain_group',sheet)


def gathered_curtain(w=850, d=190, h=2912, t=15, waist=1200, bottom=510, pinch=430, band_h=32):
    sections=[]
    for z,width,cx in [(0,bottom,-166),(waist,pinch,-186),(h,w,0)]:
        p=s3d.stroke(s3d.spline([(-width/2,-d/3),(-width/3,d/2),(-width/6,-d/2),(0,d/2),(width/6,-d/2),(width/3,d/2),(width/2,-d/3)]),t=t)
        sections.append(s3d.at(p,x=cx,z=z))
    sheet=s3d.loft('gathered_fabric',*sections)
    band=s3d.extrude('tie_band',s3d.ellipse(w=pinch+t*2,d=d+t*2),h=band_h)
    band=s3d.shell(band,t=t,open='top bottom')
    band=s3d.at(band,x=-186,z=waist-band_h/2)
    s3d.material(sheet,'fabric',color='#d0ccc2')
    s3d.material(band,'fabric',color='#b9b4a9')
    return s3d.group('gathered_curtain_group',sheet,band)
