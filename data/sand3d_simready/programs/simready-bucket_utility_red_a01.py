import sand3d as s3d
import math


def utility_bucket():
    base = s3d.at(bucket(), y=0, z=0)
    return s3d.assembly('utility_bucket', base)


def bucket(r=129, h=259, floor=6, t=3, shoulder=184, mouth=140, mouth_z=198, rim=150, lip=176, lip_w=50, tab_w=18, tab_d=44, tab_h=37):
    body = s3d.revolve('body', profile=s3d.poly([(0,0),(r-12,0),(r-4,4),(r,12),(r,shoulder),(mouth,mouth_z),(mouth-t,mouth_z),(r-t,shoulder),(r-floor,floor),(0,floor)]))
    outer = s3d.loft('mouth', s3d.at(mouth_outline(radius=mouth, reach=mouth, half=lip_w), z=mouth_z-t), s3d.at(mouth_outline(radius=mouth, reach=lip, half=lip_w), z=h-t))
    inner = s3d.loft('opening', s3d.at(mouth_outline(radius=mouth-t, reach=mouth-t, half=lip_w-t), z=mouth_z-t-t), s3d.at(mouth_outline(radius=mouth-t, reach=lip-t, half=lip_w-t), z=h+t))
    outer = s3d.cut(outer, inner)
    edge = s3d.extrude('rim', profile=mouth_outline(radius=rim, reach=lip+t, half=lip_w+t), h=t+t/2)
    edge = s3d.at(edge, z=h-t-t/2)
    edge = s3d.pocket(edge, profile=mouth_outline(radius=mouth-t, reach=lip-t, half=lip_w-t))
    body = s3d.join(body, outer, edge)
    tab = s3d.at(s3d.box('attachment', w=tab_w, d=tab_d, h=tab_h), x=mouth+tab_w/2-t, z=h-tab_h-t*4)
    twin = s3d.transform(s3d.copy(tab), mirror='x')
    s3d.material(body, kind='plastic', color='#777b78')
    s3d.material(tab, kind='plastic', color='#777b78')
    s3d.material(twin, kind='plastic', color='#777b78')
    handle = s3d.at(bail_handle(), z=73)
    root = s3d.group('bucket_group', body, tab, twin, handle)
    s3d.joint('joint_sm_handle_a01_01_joint_00', handle, s3d.local(body, x=0, y=0, z=231), kind='revolute', axis='+X', range=(0,293.8))
    return root

def mouth_outline(radius, reach, half):
    angle=math.degrees(math.acos(half/radius))
    y=-math.sqrt(radius*radius-half*half)
    return s3d.poly([(half,y),s3d.arc(center=(0,0), r=radius, start=-angle, end=180+angle),(-half,-reach),(half,-reach)])


def bail_handle(span=332, attach=149, grip=140, knee=100, depth=137, low=9, high=158, wire=3.5, grip_w=140, grip_d=12, grip_h=14):
    path=[(-attach,0,high),(-span/2,0,high),(-span/2,depth*0.68,low+40),(-knee,depth,low),(knee,depth,low),(span/2,depth*0.68,low+40),(span/2,0,high),(attach,0,high)]
    bail=s3d.wire('bail', path=path, d=wire, fillet=wire*2)
    sleeve=s3d.at(s3d.box('grip', w=grip_w, d=grip_d, h=grip_h), y=depth, z=low-grip_h/2)
    s3d.material(bail, kind='steel', color='#747777')
    s3d.material(sleeve, kind='plastic', color='#555956')
    return s3d.group('bail_handle_group', bail, sleeve)
