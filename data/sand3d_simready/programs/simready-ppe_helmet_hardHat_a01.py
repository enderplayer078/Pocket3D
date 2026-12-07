import sand3d as s3d


def hardhat():
    dome=s3d.at(shell(),x=-4.3,y=-3,z=33)
    rim=s3d.at(brim(),x=-4.3,y=0,z=0)
    band=s3d.at(rear_band(),x=-4.3,y=0,z=0)
    tab=s3d.at(mounting_tab(),x=76,y=-10,z=32)
    twin=s3d.transform(s3d.copy(tab),mirror="x",x=-8.6)
    return s3d.assembly("hardhat",dome,rim,band,tab,twin)


def shell(w=202,d=240,h=140,t=2,panel_w=85,panel_d=230,rise=3,panel_y=10):
    ob=s3d.loft("dome",s3d.station(z=-13,w=w,d=d-8,y=-4),s3d.station(z=20,w=w,d=d),s3d.station(z=33,w=199,d=240),s3d.station(z=70,w=187,d=222),s3d.station(z=87,w=174,d=207),s3d.station(z=99,w=160,d=191),s3d.station(z=108,w=145,d=174),s3d.station(z=120,w=114,d=142),s3d.station(z=130,w=86,d=104),s3d.station(z=136,w=55,d=65),s3d.station(z=h,w=2,d=2))
    cap=s3d.at(s3d.copy(ob),z=rise)
    mask=s3d.at(s3d.extrude("panel outline",s3d.rect(w=panel_w,d=panel_d,r=panel_w/2-1),h=h*2),y=panel_y,z=-h/2)
    groove=s3d.at(s3d.extrude("groove",s3d.rect(w=panel_w*0.62,d=panel_d,r=panel_w/4),h=h*2),y=-panel_d/3,z=-h/2)
    cap=s3d.intersect(cap,s3d.cut(mask,groove))
    ob=s3d.join(ob,cap)
    inner=s3d.at(s3d.scale(s3d.copy(ob),s=((w-t*2)/w,(d-t*2)/d,1)),z=-t)
    ob=s3d.split(s3d.cut(ob,inner),s3d.Frame(origin=(0,0,6),normal=(0,0.16,1)))
    s3d.material(ob,"plastic",color="#e5b52c")
    return s3d.group("shell",ob)


def brim(w=207.4,d=289.8,t=2):
    plan=[(-138,1),(-130,76),(-115,131),(-80,186),(0,w),(70,187),(110,158),(136,113),(145,70),(152,1)]
    top=[(-138,46),(-124,58),(-80,41),(0,39),(70,28),(110,23),(152,t)]
    ob=s3d.body("brim",plan=plan,top=top,bottom=[(y,z-t) for y,z in top],n=20)
    tool=s3d.at(s3d.extrude("opening",s3d.ellipse(w=195,d=233),h=80),y=-5,z=-10)
    ob=s3d.cut(ob,tool)
    s3d.material(ob,"plastic",color="#e5b52c")
    return s3d.group("brim",ob)


def rear_band(w=200,d=232,h=38,t=2,strap_w=20):
    ob=s3d.extrude("headband",s3d.ellipse(w=w,d=d),h=h+strap_w)
    inner=s3d.at(s3d.extrude("band opening",s3d.ellipse(w=w-2*t,d=d-2*t),h=h*2),z=-t)
    ob=s3d.at(s3d.cut(ob,inner),y=-15)
    ob=s3d.split(ob,s3d.Frame(origin=(0,0,h),normal=(0,0.05,-1)))
    top=[(-140,0),(-100,7),(0,28),(100,9),(140,0)]
    tool=s3d.body("lower edge",plan=[(-140,w*2),(140,w*2)],top=top,bottom=-h/3,n=20)
    ob=s3d.cut(ob,tool)
    block=s3d.at(s3d.box("adjuster",w=strap_w+t,d=7,h=h-t*3),y=-130,z=2)
    path=s3d.spline([(-70,-90,35),(-55,-55,119),(-30,-5,141),(-42,35,132),(-75,85,36)])
    strap=s3d.sweep("suspension",s3d.rect(w=strap_w,d=t),path=path,frenet=True,twist=h)
    twin=s3d.transform(s3d.copy(strap),mirror="x")
    cross=s3d.at(s3d.extrude("cross web",s3d.rect(w=60,d=strap_w/2,r=t),h=t),y=-19,z=143)
    cross2=s3d.at(s3d.copy(cross),y=35,z=133,rx=-h/3)
    for solid in [ob,block,strap,twin,cross,cross2]:
        s3d.material(solid,"plastic",color="#34383a")
    return s3d.group("rear_band",ob,block,strap,twin,cross,cross2)


def mounting_tab(w=10,d=38,h=29,pitch=150,angle=35):
    front=s3d.at(s3d.fillet(s3d.box("front tab",w=w,d=d,h=h),r=1),y=pitch/2,rz=angle)
    rear=s3d.at(s3d.fillet(s3d.box("rear tab",w=w,d=d,h=h),r=1),y=-pitch/2,z=8,rz=-angle)
    for solid in [front,rear]:
        s3d.material(solid,"plastic",color="#e5b52c")
    return s3d.group("mounting_tab",front,rear)
