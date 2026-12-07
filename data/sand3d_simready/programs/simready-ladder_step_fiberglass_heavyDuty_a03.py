import sand3d as s3d


def stepladder():
    top = s3d.at(top_plate(), y=5, z=2853)
    front = s3d.at(climbing_frame(), y=-439)
    rear = s3d.at(support_frame(), y=424)
    brace = s3d.at(spreader_brace(), x=290, y=5, z=1264)
    twin = s3d.transform(s3d.copy(brace), mirror="x")
    return s3d.assembly("stepladder", top, front, rear, brace, twin)


def top_plate(w=390, d=143, h=44, t=5):
    plate = s3d.box("platform", w=w, d=d, h=h)
    plate = s3d.shell(plate, t=t, open="bottom")
    s3d.material(plate, "aluminium", color="#929594")
    return s3d.group("top_plate", plate)


def climbing_frame(h=2872, xfoot=420, xtop=170, yfoot=-375, ytop=382, rail_w=28, rail_d=83, t=3, step_z=265, pitch=287, step_h=35, gusset_w=65, gusset_h=100, foot_w=40, foot_d=100, foot_h=6):
    rail = ladder_channel(h=h, xfoot=xfoot, xtop=xtop, yfoot=yfoot, ytop=ytop, w=rail_w, d=rail_d, t=t)
    twin = s3d.transform(s3d.copy(rail), mirror="x")
    foot = s3d.at(s3d.box("flattened_foot", w=foot_w, d=foot_d, h=foot_h), x=xfoot, y=yfoot)
    s3d.material(foot, "aluminium", color="#929594")
    foot_image = s3d.transform(s3d.copy(foot), mirror="x")
    solids = [rail, twin, foot, foot_image]
    for i in range(9):
        z = step_z + i*pitch
        x = xfoot + (xtop-xfoot)*z/h
        y = yfoot + (ytop-yfoot)*(z+step_h/2)/h
        step = s3d.at(s3d.box("tread", w=2*x-rail_w, d=rail_d, h=step_h), y=y, z=z)
        s3d.material(step, "aluminium", color="#929594")
        solids.append(step)
        for side in [-1, 1]:
            gusset = s3d.at(tread_gusset(w=gusset_w, h=gusset_h, t=t), x=x-rail_w/2, y=y+side*(rail_d-t)/2, z=z-gusset_h+t)
            image = s3d.transform(s3d.copy(gusset), mirror="x")
            solids.extend([gusset, image])
    return s3d.group("climbing_frame", *solids)


def ladder_channel(h, xfoot, xtop, yfoot, ytop, w, d, t):
    web = s3d.loft("rail_web", s3d.station(z=0, x=xfoot+w/2-t/2, y=yfoot, w=t, d=d, n=100), s3d.station(z=h, x=xtop+w/2-t/2, y=ytop, w=t, d=d, n=100))
    for side in [-1, 1]:
        flange = s3d.loft("rail_flange", s3d.station(z=0, x=xfoot, y=yfoot+side*(d-t)/2, w=w, d=t, n=100), s3d.station(z=h, x=xtop, y=ytop+side*(d-t)/2, w=w, d=t, n=100))
        web = s3d.join(web, flange)
    s3d.material(web, "aluminium", color="#929594")
    return web


def tread_gusset(w, h, t):
    gusset = s3d.extrude("tread_support", s3d.poly([(0,0), (0,h), (-w,h)]), h=t)
    gusset = s3d.at(gusset, rx=90)
    s3d.material(gusset, "aluminium", color="#929594")
    return gusset


def support_frame(h=2872, xfoot=420, xtop=170, yfoot=411, ytop=-403, rail_w=28, rail_d=43, t=3, step_z=559, pitch=287, step_h=35, gusset_w=45, gusset_h=75, foot_w=36, foot_d=60, foot_h=6):
    rail = ladder_channel(h=h, xfoot=xfoot, xtop=xtop, yfoot=yfoot, ytop=ytop, w=rail_w, d=rail_d, t=t)
    twin = s3d.transform(s3d.copy(rail), mirror="x")
    foot = s3d.at(s3d.box("flattened_foot", w=foot_w, d=foot_d, h=foot_h), x=xfoot, y=yfoot)
    s3d.material(foot, "aluminium", color="#929594")
    foot_image = s3d.transform(s3d.copy(foot), mirror="x")
    solids = [rail, twin, foot, foot_image]
    for i in range(8):
        z = step_z+i*pitch
        x = xfoot+(xtop-xfoot)*z/h
        y = yfoot+(ytop-yfoot)*(z+step_h/2)/h
        step = s3d.at(s3d.box("rung", w=2*x-rail_w, d=rail_d, h=step_h), y=y, z=z)
        s3d.material(step, "aluminium", color="#929594")
        solids.append(step)
        gusset = s3d.at(tread_gusset(w=gusset_w, h=gusset_h, t=t), x=x-rail_w/2, y=y, z=z-gusset_h+t)
        image = s3d.transform(s3d.copy(gusset), mirror="x")
        solids.extend([gusset, image])
    return s3d.group("support_frame", *solids)


def spreader_brace(w=4, d=490, h=24):
    bar = s3d.at(s3d.box("spreader", w=w, d=d, h=h), y=d/2-5)
    s3d.material(bar, "steel", color="#858887")
    return s3d.group("spreader_brace", bar)
