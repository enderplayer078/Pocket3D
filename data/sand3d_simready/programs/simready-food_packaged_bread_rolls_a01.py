import sand3d as s3d


def wrapped_pouch():
    main = s3d.at(pouch(), x=100, y=0, z=0.3)
    return s3d.assembly("wrapped_pouch", main)


def pouch(w=270, h=96, neck=30):
    sections = []
    for y, width, height in [(-103, neck, neck), (-78, 118, 65), (-39, 211, 91), (2, 237, h), (90, 253, 86), (190, 260, 76), (238, w, 55), (254, 260, 20)]:
        sections.append(s3d.station(z=y, w=width, d=height*1.5, x=max(0, y-90)/12, y=-height/4-max(0, -y-78), n=2.2))
    skin = s3d.loft("swollen_wrapper", *sections)
    skin = s3d.dent(skin, points=[(neck, -h*0.8, -h*0.65), (-neck, -h*0.8, -h*0.65)], r=neck, depth=neck/2)
    skin = s3d.at(skin, rx=-90)
    skin = s3d.split(skin, s3d.Frame(), keep="above")
    margin = s3d.extrude("sealed_margin", s3d.poly([(-w/2, 238), (-w/2, 289), (-w/3, 260), (w/2+neck*0.8, 264), (w/2, 238)]), h=neck/12)
    margin = s3d.at(margin, z=neck, ry=-neck/12)
    skin = s3d.join(skin, margin)
    s3d.material(skin, "plastic", color="#deded9", roughness=0.48)
    tail = s3d.at(flared_tail(), x=0, y=-100, z=0)
    return s3d.group("pouch", skin, tail)


def flared_tail(w=181, d=137, h=65, t=2):
    folds = []
    edge = [(-65, -125, 45), (-40, -d, h), (-15, -130, 10), (10, -130, 60), (35, -115, 12), (65, -90, 50), (105, -55, 35), (85, -25, 8)]
    for reverse in (False, True):
        rim = [(x, y, t if reverse else z) for x, y, z in edge]
        for a, b in zip(rim[:-1], rim[1:]):
            ma = (a[0], a[1]/2, a[2] if reverse else a[2]*0.8)
            mb = (b[0], b[1]/2, b[2] if reverse else b[2]*0.8)
            folds.append(fan_pleat(a=ma, b=mb, neck=(-10, 0, 38), t=t))
            folds.append(fan_pleat(a=a, b=b, neck=ma, t=t))
            folds.append(fan_pleat(a=b, b=mb, neck=ma, t=t))
    return s3d.group("flared_tail", *folds)


def fan_pleat(a, b, neck, t):
    u = tuple(a[i]-neck[i] for i in range(3))
    v = tuple(b[i]-neck[i] for i in range(3))
    normal = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    length = sum(q*q for q in u)**0.5
    projection = sum(u[i]*v[i] for i in range(3))/length
    across = (sum(q*q for q in v)-projection*projection)**0.5
    face = s3d.Frame(origin=neck, normal=normal, up=u)
    solid = s3d.extrude("radial_pleat", s3d.poly([(0, 0), (0, length), (-across, projection)]), h=t, both=True, on=face)
    s3d.material(solid, "plastic", color="#deded9", roughness=0.48)
    return solid
