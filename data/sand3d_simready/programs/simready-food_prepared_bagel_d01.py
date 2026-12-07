import sand3d as s3d


def rounded_ring():
    ring = s3d.at(uneven_ring(), x=-0.2, y=0.2)
    return s3d.assembly("rounded_ring", ring)


def uneven_ring(path_w=86, path_d=74, tube_w=34, tube_h=34, height=18.8, steps=48, width_wave=2, height_wave=2, pinch=2, sag=0.8, lean=3, swell=2, dip=3):
    sections = []
    for frame in s3d.ring(n=steps, r=1):
        c, t, unused = frame.origin
        diagonal = 4*c*c*t*t
        hollow = (2*max(0,-c)*max(0,t))**4
        radial = tube_w - width_wave * t*t
        tall = tube_h - height_wave*t*t-t
        plane = s3d.Frame(origin=((path_w/2-pinch*diagonal)*c, (path_d/2-pinch*diagonal)*t, height-sag*diagonal+t/2-2*t*diagonal), normal=(t, -c, 0), up=(0, 0, 1))
        upper_inner = 0.31-0.1*c-0.03*t
        bulge = swell*diagonal
        lower_inner = 0.38+0.04*(t-c)
        profile = s3d.spline(pts=[(0,-tall/2), (radial*(0.32-0.04*c),-tall*0.35), (radial/2,0), (radial*(0.38+0.03*c)+bulge-dip*hollow,tall*0.35-dip*hollow/2), (lean*(1+c)/2+bulge,tall/2-dip*hollow), (-radial*upper_inner+bulge,tall*0.35-dip*hollow/2), (-radial/2,0), (-radial*lower_inner,-tall*0.35)], closed=True)
        sections.append(s3d.at(profile, on=plane))
    rim = s3d.loft("rim", *sections, loop=True)
    s3d.material(rim, kind="rubber", color="#e6e6e6")
    return s3d.group("uneven_ring", rim)
