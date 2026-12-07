import sand3d as s3d
import math


def desk_lamp():
    base = s3d.at(base_01(), y=-9.5, z=1)
    frame = s3d.at(frame_01(), y=-111.5, z=91)
    s3d.joint('joint_frame_01_joint_00', frame, s3d.local(base, x=0, y=23, z=118), kind='revolute', axis='+Z', range=(-60,60))
    return s3d.assembly('desk_lamp', base, frame)


def base_01(w=26, d=73, h=90, wall=9, screw_d=7, screw_y=1.5, jaw_z=15, top_t=12, back_y=32, back_d=9, screw_h=65, pad_d=20, handle_l=40, handle_d=3):
    back = s3d.at(s3d.box('back', w=w, d=back_d, h=h-jaw_z), y=back_y, z=jaw_z)
    top = s3d.at(s3d.box('upper_jaw', w=w, d=d, h=top_t), z=h-top_t)
    bottom = s3d.at(s3d.box('lower_jaw', w=w, d=d*2/3, h=wall), y=d/6, z=jaw_z)
    clamp = s3d.join(back, top, bottom)
    s3d.fillet(clamp, r=2)
    screw = s3d.at(s3d.cylinder('screw', d=screw_d, h=screw_h), y=screw_y)
    pad = s3d.at(s3d.cylinder('pressure_pad', d=pad_d, h=wall/2), y=screw_y, z=screw_h)
    handle = s3d.at(s3d.cylinder('handle', d=handle_d, h=handle_l), x=-handle_l/2, y=screw_y, z=wall/2, ry=90)
    s3d.material(clamp, 'painted_metal', color='#484c50')
    s3d.material(screw, 'steel')
    s3d.material(pad, 'steel')
    s3d.material(handle, 'steel')
    return s3d.group('base_01', clamp, screw, pad, handle)


def frame_01(rail_w=16, rail_t=10, gap=16, disc_d=46, disc_t=21, low_y=125.5, low_z=27, elbow_y=267.5, elbow_z=398, end_y=-165.5, end_z=348, head_w=575, head_d=98, head_h=34, head_y=-240.5, head_z=287, mount_d=40, mount_h=22, neck_d=11):
    lower = arm_rails('lower', y0=low_y, z0=low_z, y1=elbow_y, z1=elbow_z, w=rail_w, t=rail_t, gap=gap)
    upper = arm_rails('upper', y0=end_y, z0=end_z, y1=elbow_y, z1=elbow_z, w=rail_w, t=rail_t, gap=gap)
    discs=[]
    for y,z in [(low_y,low_z),(elbow_y,elbow_z),(end_y,end_z)]:
        plate=s3d.at(s3d.cylinder('pivot', d=disc_d, h=disc_t), x=-disc_t/2, y=y, z=z, ry=90)
        axle=s3d.at(s3d.cylinder('axle', d=disc_d/5, h=disc_t+rail_t), x=-(disc_t+rail_t)/2, y=y, z=z, ry=90)
        s3d.material(plate, 'painted_metal', color='#55595c')
        s3d.material(axle, 'steel')
        discs.extend([plate,axle])
    profile=s3d.poly([(-head_d/2,0),(head_d*2/5,0),(head_d/2,head_h/4),(head_d/2,head_h*3/4),(0,head_h),(-head_d/6,head_h*9/10),(-head_d/2,head_h*2/5)])
    head=s3d.at(s3d.extrude('lamp_head', profile, h=head_w), x=-head_w/2, y=head_y, z=head_z, rx=90, rz=90)
    s3d.fillet(head, r=3, edges='side')
    mount=s3d.at(s3d.dome('mount', d=mount_d, h=mount_h), y=head_y+head_d/6, z=head_z+head_h-2)
    neck=s3d.wire('neck', path=s3d.spline([(0,head_y+head_d/6,head_z+head_h+mount_h/2),(0,end_y-rail_t*2,end_z-rail_t),(0,end_y,end_z)]), d=neck_d)
    s3d.material(head, 'painted_metal', color='#62686c')
    s3d.material(mount, 'painted_metal', color='#62686c')
    s3d.material(neck, 'chrome')
    return s3d.group('frame_01', lower, upper, discs, head, mount, neck)


def arm_rails(name, y0, z0, y1, z1, w, t, gap):
    length=math.hypot(y1-y0,z1-z0)
    angle=-math.degrees(math.atan2(y1-y0,z1-z0))
    rail=s3d.box(name, w=w, d=t, h=length)
    twin=s3d.at(s3d.copy(rail), y=(gap+t)/2)
    rail=s3d.at(rail, y=-(gap+t)/2)
    rails=s3d.join(rail,twin)
    rails=s3d.transform(rails, rx=angle, y=y0, z=z0)
    s3d.material(rails, 'painted_metal', color='#53585c')
    return rails