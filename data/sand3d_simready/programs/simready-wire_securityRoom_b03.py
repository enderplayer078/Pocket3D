import sand3d as s3d


def barrier():
    c = s3d.at(central_upright(), x=1258, y=-8)
    a = s3d.at(end_upright_a(), x=1258, y=-1281)
    b = s3d.at(end_upright_b(), x=1258, y=1265)
    fa = s3d.at(bay_frame_a(), x=1253, y=-644.5, z=54)
    fb = s3d.at(bay_frame_b(), x=1253, y=628.5, z=54)
    return s3d.assembly('barrier', c, a, b, fa, fb)


def central_upright(w=50, h=3073, foot=137.3, t=8, cap=51):
    post = s3d.box('post', w=w, d=w, h=h-t)
    base = s3d.box('foot', w=foot, d=w, h=t)
    lid = s3d.at(s3d.box('cap', w=cap, d=cap, h=t), z=h-t)
    solid = s3d.join(post, base, lid)
    s3d.material(solid, 'steel', color='#888b89')
    return s3d.group('central_upright', solid)


def end_upright_a(w=50, h=3073, foot=137, t=8, cap=51):
    solid = upright_end(w=w, h=h, foot=foot, t=t, cap=cap)
    return s3d.group('end_upright_a', solid)


def upright_end(w, h, foot, t, cap):
    post = s3d.box('post', w=w, d=w, h=h-t)
    base = s3d.box('foot', w=w, d=foot, h=t)
    lid = s3d.at(s3d.box('cap', w=cap, d=cap, h=t), z=h-t)
    solid = s3d.join(post, base, lid)
    s3d.material(solid, 'steel', color='#888b89')
    return solid


def end_upright_b(w=50, h=3073, foot=137, t=8, cap=51):
    solid = upright_end(w=w, h=h, foot=foot, t=t, cap=cap)
    return s3d.group('end_upright_b', solid)


def bay_frame_a(w=30, d=1228, h=2996, rail=36, middle=72):
    solid = rail_frame(w=w, d=d, h=h, rail=rail, middle=middle)
    mesh = s3d.at(wire_grid_a(), x=9, z=28)
    return s3d.group('bay_frame_a', solid, mesh)


def rail_frame(w, d, h, rail, middle):
    solid = s3d.box('bottom_rail', w=w, d=d, h=rail)
    top = s3d.at(s3d.box('top_rail', w=w, d=d, h=rail), z=h-rail)
    mid = s3d.at(s3d.box('middle_rail', w=w, d=d, h=middle), z=(h-middle)/2)
    side = s3d.at(s3d.box('edge_rail', w=w, d=rail, h=h), y=(d-rail)/2)
    other = s3d.at(s3d.copy(side), y=-(d-rail)/2)
    solid = s3d.join(solid, top, mid, side, other)
    s3d.material(solid, 'steel', color='#888b89')
    return solid


def wire_grid_a(d=1190, h=2940, wire=6, pitch=76.2, rows=39, row_pitch=74.8, columns=15):
    solid = welded_grid(d=d, h=h, wire=wire, pitch=pitch, rows=rows, row_pitch=row_pitch, columns=columns)
    return s3d.group('wire_grid_a', solid)


def welded_grid(d, h, wire, pitch, rows, row_pitch, columns):
    vertical = s3d.cylinder('vertical_wire', d=wire, h=h)
    verticals = s3d.at(vertical, x=-wire/2, on=s3d.grid(nx=1, ny=columns, py=pitch))
    horizontal = s3d.at(s3d.cylinder('horizontal_wire', d=wire, h=d), x=-d/2, ry=90)
    frame = s3d.Frame(origin=(wire/2, 0, h/2), normal=(1, 0, 0), up=(0, 0, 1))
    horizontals = s3d.at(horizontal, on=s3d.grid(nx=1, ny=rows, py=row_pitch, on=frame))
    solid = s3d.merge(verticals, horizontals)
    s3d.material(solid, 'steel', color='#929593')
    return solid


def bay_frame_b(w=30, d=1228, h=2996, rail=36, middle=72):
    solid = rail_frame(w=w, d=d, h=h, rail=rail, middle=middle)
    mesh = s3d.at(wire_grid_b(), x=9, z=28)
    return s3d.group('bay_frame_b', solid, mesh)


def wire_grid_b(d=1190, h=2940, wire=6, pitch=76.2, rows=39, row_pitch=74.8, columns=15):
    solid = welded_grid(d=d, h=h, wire=wire, pitch=pitch, rows=rows, row_pitch=row_pitch, columns=columns)
    return s3d.group('wire_grid_b', solid)
