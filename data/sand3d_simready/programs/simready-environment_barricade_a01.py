import sand3d as s3d


def barrier():
    panel = s3d.at(body(), x=-1.4, y=1.3)
    rail = s3d.at(top_rail(), x=-1.4, y=1.3, z=716)
    ends = s3d.at(end_supports(), x=-1.4, y=1.3)
    return s3d.assembly("barrier", panel, rail, ends)


def body(d=1280, h=716, flat=32.5, bulge=55, foot=150, t=7, shoulder=70, lower=105, border=362, upper=682):
    outline = s3d.poly([(-flat,h), (flat,h), (flat,350), s3d.spline([(flat,350),(bulge,220),(bulge,lower)]), (-bulge,lower), s3d.spline([(-bulge,lower),(-bulge,220),(-flat,350)])])
    panel = s3d.at(s3d.extrude("panel", outline, h=d), y=d/2, rx=90)
    path = s3d.spline([(0,shoulder),(bulge,shoulder),(shoulder,60),(110,35),(foot-t,22),(foot-t,t)])
    lip = s3d.at(s3d.extrude("foot_lip", s3d.stroke(path,t=t), h=d), y=d/2, rx=90)
    other = s3d.transform(s3d.copy(lip), mirror="x")
    wave=s3d.spline([(0,t/2),(2*t,t/2),(4*t,3*t),(7*t,3*t),(8*t,t/2),(10*t,t/2),(11*t,3*t),(14*t,3*t),(16*t,t/2),(foot-t,t/2),(foot-t,22)])
    sole=s3d.at(s3d.extrude("stepped_sole",s3d.stroke(wave,t=t),h=d),y=d/2,rx=90)
    sole_image=s3d.transform(s3d.copy(sole),mirror="x")
    stem = s3d.box("foot_stem", w=26, d=d, h=shoulder)
    skirt = s3d.at(s3d.box("skirt_core", w=2*bulge, d=d, h=lower-shoulder+t), z=shoulder-t)
    rails = []
    for z in (border,upper):
        bead = s3d.at(s3d.cylinder("border", d=18, h=d), x=flat-t/2, y=d/2, z=z, rx=90)
        rails.extend([bead,s3d.transform(s3d.copy(bead), mirror="x")])
    result = s3d.join(panel, lip, other, stem, skirt, sole, sole_image, rails)
    s3d.material(result, "plastic", color="#777b79")
    return s3d.group("body_group", result)


def top_rail(w=100, d=1335, h=114.2, length=1300, recess_l=440, recess_d=60, pitch=660, depth=27, rim=6):
    p = s3d.poly([(-33,0),(33,0),(47,38),s3d.spline([(47,38),(w/2,77),(38,96),(0,h),(-38,96),(-w/2,77),(-47,38)]),(-33,0)])
    rail = s3d.at(s3d.extrude("rail", p, h=length), y=length/2, rx=90)
    cap = s3d.at(s3d.cylinder("end_cap", d=56, h=d-rim), y=(d-rim)/2, z=54, rx=90)
    rail=s3d.join(rail,cap)
    for side in ("+X","-X"):
        frames = s3d.grid(nx=2, px=pitch, on=s3d.bbox(rail,side)).move(y=64)
        rail = s3d.pocket(rail, s3d.slot(l=recess_l,d=recess_d), depth=depth, on=frames)
    curl=s3d.at(s3d.tube("curled_rim",d=48,d_in=36,h=rim),y=d/2,z=54,rx=90)
    curl_image=s3d.transform(s3d.copy(curl),mirror="y")
    rail=s3d.join(rail,curl,curl_image)
    s3d.material(rail,"plastic",color="#777b79")
    return s3d.group("top_rail_group",rail)


def end_supports(w=313, d=1300, h=720, t=12):
    p=s3d.poly([(-w/2,8),(-w/2,20),(-70,65),(-55,160),(-32,h),(32,h),(55,160),(70,65),(w/2,20),(w/2,8),(60,52),(24,65),(-24,65),(-60,52)])
    end=s3d.at(s3d.extrude("end_brace",p,h=t),y=d/2,rx=90)
    twin=s3d.transform(s3d.copy(end),mirror="y")
    result=s3d.join(end,twin)
    s3d.material(result,"plastic",color="#6e7270")
    return s3d.group("end_supports_group",result)
