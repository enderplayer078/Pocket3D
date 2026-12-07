import sand3d as s3d


def stepped_ramp():
    b = s3d.at(base(), x=-23.4, y=0, z=0)
    deck = s3d.at(stepped_deck(), x=-23.4, y=0, z=0)
    back = s3d.at(back_support(), x=-23.8, y=0, z=0)
    middle = s3d.at(middle_support(), x=-23.4, y=0, z=0)
    return s3d.assembly("stepped_ramp", b, deck, back, middle)


def base(w=120, rear=-78, front=122, t=3, hump_y=-20, hump_h=5, apron_start=52, apron_h=24, core_w=104, rim=1.2):
    p = s3d.poly([(rear,0),(-38,0),s3d.spline([(-38,0),(hump_y,hump_h),(-9,0)]),(front,0),(front,t),(-9,t),s3d.spline([(-9,t),(hump_y,hump_h+t),(-38,t)]),(rear,t)])
    plate = s3d.at(s3d.extrude("base", p, h=w, both=True), rx=90, rz=90)
    apron = s3d.at(s3d.extrude("apron_support",s3d.poly([(apron_start,t/2),(front,t/2),(front,t+2),s3d.spline([(front,t+2),(97,10),(73,16),(apron_start,apron_h)])]),h=core_w,both=True),rx=90,rz=90)
    edge_profile=s3d.poly([(rear,t-rim),(front,t-rim),(front,t+rim),(-9,t+rim),s3d.spline([(-9,t+rim),(hump_y,hump_h+t+rim),(-38,t+rim)]),(rear,t+rim)])
    edge=s3d.at(s3d.extrude("edge_border",edge_profile,h=rim,both=True),x=(w-rim)/2,rx=90,rz=90)
    twin=s3d.transform(s3d.copy(edge),mirror="x")
    s3d.join(plate,apron,edge,twin)
    s3d.material(plate, "plastic", color="#e6e6e6")
    return s3d.group("base", plate)


def stepped_deck(w=120, rear=-68, high=109, front=122, low=7, drop=5, run=1.5, thickness=3):
    ledges=[(-46,97),(-32,87),(-18,76),(-4,65),(10,54),(25,44),(42,35),(59,27),(77,21)]
    pts=[(rear,high)]
    for y,z in ledges:
        pts.extend([(y,z),(y+run,z-drop)])
    pts.extend([(front,low),(front,low-thickness),s3d.spline([(front,low-thickness),(53,22),(-4,56),(rear,high-thickness)])])
    skin=s3d.at(s3d.extrude("stepped_skin", s3d.poly(pts), h=w, both=True), rx=90, rz=90)
    s3d.material(skin,"plastic",color="#e6e6e6")
    return s3d.group("stepped_deck",skin)


def back_support(w=104, rear=-78, face=-38, top=109, shoulder=-68, foot=2, wall=3, full_w=120):
    core=s3d.at(s3d.extrude("rear_core",s3d.poly([(rear,foot),(face,foot),(face,84),(shoulder,top),(rear,100)]),h=w,both=True),rx=90,rz=90)
    back=s3d.at(s3d.extrude("back_wall",s3d.poly([(rear,0),(rear+wall,0),(rear+wall,98),(shoulder,top-wall),(shoulder,top),(rear,100)]),h=full_w,both=True),rx=90,rz=90)
    s3d.join(core,back)
    s3d.material(core,"plastic",color="#e6e6e6")
    return s3d.group("back_support",core)


def middle_support(w=104, rear=-6, front=20, bottom=2, high=60, low=42):
    core=s3d.at(s3d.extrude("middle_core",s3d.poly([(rear,bottom),(front,bottom),(front,low),(rear,high)]),h=w,both=True),rx=90,rz=90)
    s3d.material(core,"plastic",color="#e6e6e6")
    return s3d.group("middle_support",core)
