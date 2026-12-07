import sand3d as s3d


def cord_coil():
    coil = s3d.at(coiled_cord(), x=0, y=10, z=0)
    ret = s3d.at(returning_length(), x=0, y=0, z=0)
    cross = s3d.at(crossing_length(), x=0, y=0, z=0)
    sleeve = s3d.at(inline_sleeve(), x=49, y=73, z=5)
    terminal = s3d.at(terminal_block(), x=96, y=-31, z=1)
    plug = s3d.at(pronged_end(), x=-5, y=-70, z=4)
    return s3d.assembly('cord_coil', coil, ret, cross, sleeve, terminal, plug)


def coiled_cord(w=186, d=178, cord=3.6, turns=12, spacing=2.5):
    parts = []
    for i in range(turns):
        lift = (i%3)*cord/2
        path = s3d.spline([(w/2,0,cord), (w*0.36,d*0.34,cord+lift/2), (0,d/2,cord+lift/2), (-w*0.36,d*0.35,cord), (-w/2,0,cord), (-w*0.34,-d*0.35,cord+lift), (0,-d/2,cord+1.5*lift), (w*0.35,-d*0.35,cord+lift/2)], loop=True)
        ob = s3d.wire('coil_turn', path=path, d=cord)
        ob = s3d.scale(ob, s=1-i*spacing/w)
        ob = s3d.at(ob, x=i*spacing/5, y=0, z=(i%3)*cord/2-cord/3, rz=i*spacing)
        s3d.material(ob, kind='rubber', color='#292b2d')
        parts.append(ob)
    lead = s3d.wire('outer_lead', path=s3d.spline([(96,-41,4),(98,0,4),(73,60,5),(5,86,8),(-65,67,5),(-90,0,6),(-65,-58,3),(0,-85,3)]), d=cord)
    s3d.material(lead, kind='rubber', color='#292b2d')
    return s3d.group('coiled_cord', *parts, lead)


def returning_length(cord=3.4):
    path = s3d.spline([(-52,69,7),(-33,69,5),(-18,53,3),(-26,26,2),(-53,-4,7),(-58,-36,10),(-38,-61,12),(-10,-70,17)])
    ob = s3d.wire('rounded_return', path=path, d=cord)
    s3d.material(ob, kind='rubber', color='#292b2d')
    return s3d.group('returning_length', ob)


def crossing_length(cord=3.2):
    path = s3d.spline([(-53,69,7),(-15,77,7),(18,61,4),(43,23,5),(55,-23,9),(52,-60,14),(33,-76,16),(-13,-75,16)])
    ob = s3d.wire('crossing_cord', path=path, d=cord)
    s3d.material(ob, kind='rubber', color='#292b2d')
    return s3d.group('crossing_length', ob)


def inline_sleeve(w=20, d=7, h=6, angle=-38):
    ob = s3d.box('sleeve', w=w, d=d, h=h)
    ob = s3d.at(ob, rz=angle)
    s3d.material(ob, kind='plastic', color='#242628')
    return s3d.group('inline_sleeve', ob)


def terminal_block(w=8, d=16, h=7, angle=-55):
    ob = s3d.box('terminal', w=w, d=d, h=h)
    ob = s3d.at(ob, rz=angle)
    s3d.material(ob, kind='plastic', color='#242628')
    return s3d.group('terminal_block', ob)


def pronged_end(w=15, d=8, h=6, pin=3, pitch=13, length=14):
    ob = s3d.box('plug', w=w, d=d, h=h)
    s3d.material(ob, kind='plastic', color='#242628')
    pins = s3d.at(s3d.box('prongs', w=pin, d=pin, h=length), on=s3d.grid(nx=2, px=pitch), y=d/2, z=h/2, rx=-30)
    s3d.material(pins, kind='steel', color='#a4a5a5')
    return s3d.group('pronged_end', ob, pins)
