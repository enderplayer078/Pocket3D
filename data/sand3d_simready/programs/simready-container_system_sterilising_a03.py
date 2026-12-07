import sand3d as s3d


def storage_box():
    root=s3d.at(container(),x=9,y=-6,z=0)
    neg=s3d.at(catch_negative(),x=9,y=-163,z=132)
    pos=s3d.at(catch_positive(),x=9,y=151,z=132)
    s3d.joint('joint_lock_02_joint_00',neg,on=s3d.local(root,x=0,y=-156,z=189),kind='revolute',axis='-X',range=(0,180))
    s3d.joint('joint_lock_01_joint_00',pos,on=s3d.local(root,x=0,y=155,z=189),kind='revolute',axis='-X',range=(-180,0))
    return s3d.assembly('storage_box',root,neg,pos)


def container(w=280,d=291,h=195,r=31,bottom_r=14,lid_w=301.3,lid_d=312,lid_h=11,relief_h=6,arm=160,band=23,plate_w=227,plate_h=54,plate_t=3):
    body=s3d.extrude('body',s3d.rect(w=w,d=d,r=r),h=h)
    body=s3d.fillet(body,r=bottom_r,edges='bottom')
    lid=s3d.at(s3d.extrude('lid',s3d.rect(w=lid_w,d=lid_d,r=r),h=lid_h),z=h-lid_h/5)
    lid=s3d.fillet(lid,r=lid_h/4,edges='top bottom')
    a=arm
    b=band/2
    outline=s3d.poly([(-b,-a),(b,-a),(b,-b),(a,-b),(a,b),(b,b),(b,a),(-b,a),(-b,b),(-a,b),(-a,-b),(-b,-b)],fillet=band/2)
    cross=s3d.at(s3d.extrude('cross',outline,h=relief_h),z=h+lid_h-lid_h/5-relief_h/5,rz=45)
    cross=s3d.fillet(cross,r=relief_h/2,edges='top')
    plates=s3d.box('label_plate',w=plate_w,d=plate_t,h=plate_h)
    plates=s3d.pocket(plates,s3d.rect(w=plate_w-plate_t*4,d=plate_h-plate_t*4),depth=plate_t/2,on=s3d.local(plates,y=plate_t/2,z=plate_h/2,rx=-90))
    plates=s3d.at(plates,y=d/2+plate_t/2,z=h-plate_h-lid_h)
    body=s3d.join(body,lid,cross)
    for ob in (body,plates):
        s3d.material(ob,'painted_metal',color='#626b65')
    return s3d.group('container',body,plates)


def catch_negative(w=89,d=13,h=62,t=2,opening=28,opening_h=43,hinge_w=54,hinge_d=8):
    plate=s3d.box('catch',w=w,d=t,h=h-hinge_d)
    plate=s3d.pocket(plate,s3d.rect(w=opening,d=opening_h),on=s3d.local(plate,y=-t/2,z=t+opening_h/2,rx=90),depth=t*2)
    plate=s3d.at(plate,y=-t,z=t)
    lip=s3d.box('lip',w=w,d=d,h=t)
    hinge=s3d.at(s3d.tube('hinge',d=hinge_d,d_in=hinge_d-t*2,h=hinge_w),x=-hinge_w/2,y=t/2,z=h-hinge_d/2,ry=90)
    for ob in (plate,lip,hinge):
        s3d.material(ob,'steel',color='#707773')
    return s3d.group('catch_negative',plate,lip,hinge)


def catch_positive(w=89,d=13,h=62,t=2,opening=28,opening_h=43,hinge_w=54,hinge_d=8):
    plate=s3d.box('catch',w=w,d=t,h=h-hinge_d)
    plate=s3d.pocket(plate,s3d.rect(w=opening,d=opening_h),on=s3d.local(plate,y=t/2,z=t+opening_h/2,rx=-90),depth=t*2)
    plate=s3d.at(plate,y=t,z=t)
    lip=s3d.box('lip',w=w,d=d,h=t)
    hinge=s3d.at(s3d.tube('hinge',d=hinge_d,d_in=hinge_d-t*2,h=hinge_w),x=-hinge_w/2,y=-t,z=h-hinge_d/2,ry=90)
    for ob in (plate,lip,hinge):
        s3d.material(ob,'steel',color='#707773')
    return s3d.group('catch_positive',plate,lip,hinge)
