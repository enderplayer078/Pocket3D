import sand3d as s3d


def kettle():
    body = s3d.at(kettle_body(), z=1)
    handle = s3d.at(arch_handle(), z=88)
    s3d.joint('joint_sm_kitchenware_kettle_g01_handle_joint_00', handle, on=s3d.local(body, x=0, y=-1, z=91), kind='revolute', axis='+Y', range=(-88,88))
    return s3d.assembly('kettle', body, handle)


def kettle_body(radius=89, rim=99, shoulder=75, crown=116, lid_r=48, lid_h=17, knob=17, spout_end=-160, spout_h=92):
    profile = s3d.poly([(0,0),(rim,0),(rim,2),(radius+6,5),(radius+5,10),s3d.spline([(radius+5,10),(radius,24),(radius,65),(radius-2,80),(shoulder,98),(lid_r,crown)]),(0,crown)])
    body = s3d.revolve('body', profile)
    body = s3d.shell(body, t=1, open='top')
    lip = s3d.at(s3d.tube('lid_lip', d=lid_r*2, d_in=(lid_r-1)*2, h=2), z=crown-1)
    lid = s3d.at(s3d.shell(s3d.dome('lid', d=lid_r*2, h=lid_h), t=1, open='bottom'), z=crown)
    knob_ob = s3d.at(s3d.dome('knob', d=knob, h=knob/2), z=crown+lid_h+3)
    neck = s3d.at(s3d.cylinder('knob_neck', d=knob/2, h=5), z=crown+lid_h-1)
    path = s3d.spline([(0,-radius+4,47),(0,-112,49),(0,-133,83),(0,spout_end,spout_h)])
    spout = s3d.sweep('spout', s3d.circle(d=38), path=path, scale=0.36)
    spout = s3d.shell(spout, t=1, open='end')
    plates = s3d.at(s3d.box('mount', w=15, d=3, h=20), y=radius-1, z=74)
    plate2 = s3d.transform(s3d.copy(plates), mirror='y')
    result = s3d.group('kettle_body', body, lip, lid, knob_ob, neck, spout, plates, plate2)
    s3d.material(result, kind='steel', color='#a7a9ab')
    return result


def arch_handle(width=28, thick=3, base=88, side=87, reach=108, top=197, grip_w=37, grip_l=80, grip_t=12):
    strap = s3d.loft('strap',
        s3d.station(z=0, w=width/2, d=thick, y=side, n=4),
        s3d.station(z=24, w=15, d=thick, y=side, n=4),
        s3d.station(z=47, w=18, d=thick, y=95, n=4),
        s3d.station(z=80, w=23, d=thick, y=reach-1, n=4),
        s3d.station(z=92, w=26, d=thick, y=103, n=4),
        s3d.station(z=103, w=width, d=thick, y=78, n=4),
        s3d.station(z=top-base, w=width, d=thick, y=grip_l/2-1, n=4))
    other = s3d.transform(s3d.copy(strap), mirror='y')
    sections = []
    for i in range(13):
        y = -grip_l/2 + grip_l*i/12
        bulge = 1 if i%3 else 0
        section = s3d.rect(w=grip_w-3+bulge*3, d=grip_t-2+bulge*2, r=4)
        sections.append(s3d.at(section, y=y, z=top-base+3-4*(y/(grip_l/2))**2, rx=90))
    grip = s3d.loft('grip', *sections)
    s3d.material([strap, other], kind='steel', color='#85888a')
    s3d.material(grip, kind='rubber', color='#252525')
    return s3d.group('arch_handle', strap, other, grip)
