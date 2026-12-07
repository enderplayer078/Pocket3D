import sand3d as s3d
import math


def coilover():
    core = s3d.at(damper_core(), z=39)
    eye = s3d.at(mounting_eye(), z=0)
    seat = s3d.at(lower_spring_seat(), z=172)
    spring = s3d.at(coil_spring(), z=184)
    top = s3d.at(upper_mount(), z=508)
    return s3d.assembly("coilover", core, eye, seat, spring, top)


def damper_core(d=45, h=506, step=280, sleeve_d=49, shoulder=385, upper_d=65, rise=24):
    a = s3d.revolve("damper", s3d.poly([(0,0),(d/2-6,0),(d/2,12),(d/2,step),(sleeve_d/2,step+2),(sleeve_d/2,shoulder),(upper_d/2,shoulder+rise),(upper_d/2,h),(0,h)]))
    s3d.material(a, "steel", color="#777b80", roughness=0.32)
    return s3d.group("damper_core", a)


def mounting_eye(w=42, d=32, bore=20, neck_d=24, h=44):
    a = s3d.at(s3d.cylinder("eye", d=w, h=d), y=d/2, z=w/2, rx=90)
    s3d.hole(a, d=bore, on=a.face("top"))
    neck = s3d.at(s3d.cylinder("neck", d=neck_d, h=h-w/2), z=w/2)
    s3d.join(a, neck)
    s3d.material(a,"steel", color="#777b80")
    return s3d.group("mounting_eye",a)


def lower_spring_seat(d=127, lip=5, base=14, rim=112, inner=80, h=28):
    a = s3d.revolve("lower_perch", s3d.poly([(0,0),(d/2,0),(d/2,lip),(rim/2,base),(rim/2,base+4),(inner/2,base+4),(inner/2,h),(0,h)]))
    s3d.material(a,"painted_metal", color="#34383c")
    return s3d.group("lower_spring_seat",a)


def coil_spring(wire_d=18, r0=48, r1=66, pitch=40, h=340, start=6):
    turns=int(h/pitch)
    coils=[]
    for i in range(turns+1):
        height=min(pitch,h-i*pitch)
        radius=r0+(r1-r0)*(i*pitch+height/2)/h
        coil=s3d.at(s3d.wire("coil",s3d.helix(d=radius*2,pitch=pitch,h=height),d=wire_d),z=start+i*pitch)
        coils.append(coil)
    a=s3d.join(coils[0],coils[1:])
    s3d.material(a,"painted_metal",color="#303438",roughness=0.28)
    return s3d.group("coil_spring",a)


def upper_mount(plate_d=153, plate_z=21, plate_t=20, seat_d=145, seat_h=9, boss_d=78, boss_h=12, cap_d=64, cap_h=5, stud_r=62, stud_d=11, stud_h=31, nut_d=21, nut_h=8, center_h=31, tab_w=18, tab_d=170):
    a=s3d.at(s3d.cylinder("upper_seat",d=seat_d,h=seat_h),z=0)
    plate=s3d.at(s3d.cylinder("plate",d=plate_d,h=plate_t),z=plate_z)
    neck=s3d.cylinder("seat_neck",d=boss_d,h=plate_z+plate_t)
    tabs=s3d.at(s3d.box("edge_tabs",w=tab_w,d=tab_d,h=plate_t/2),z=plate_z+plate_t/4)
    boss=s3d.at(s3d.cone("boss",d=boss_d,h=boss_h,d2=cap_d),z=plate_z+plate_t-1)
    cap=s3d.at(s3d.cylinder("cap",d=cap_d,h=cap_h),z=plate_z+plate_t+boss_h-2)
    pin=s3d.at(s3d.cylinder("central_pin",d=stud_d,h=center_h),z=plate_z+plate_t+boss_h-1)
    nuts=s3d.at(s3d.cylinder("stud_bases",d=nut_d,h=nut_h),on=s3d.ring(n=3,r=stud_r),z=plate_z+plate_t-1)
    studs=s3d.at(s3d.cylinder("studs",d=stud_d,h=stud_h),on=s3d.ring(n=3,r=stud_r),z=plate_z+plate_t+nut_h-1)
    s3d.join(a,plate,neck,tabs,boss,cap,pin,nuts,studs)
    s3d.material(a,"steel",color="#85888b",roughness=0.4)
    return s3d.group("upper_mount",a)
