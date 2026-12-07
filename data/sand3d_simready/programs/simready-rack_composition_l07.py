import sand3d as s3d


def loaded_rack():
    frame = s3d.at(rack_frame(), z=0)
    bottom = s3d.at(bottom_trays(), z=620)
    second = s3d.at(second_trays(), z=1220)
    third = s3d.at(third_trays(), z=1820)
    top = s3d.at(top_trays(), z=2420)
    return s3d.assembly("loaded_rack", frame, bottom, second, third, top)


def rack_frame(w=3050, d=1150, h=2490, post=48, beam=80, lip=48, sheet=6, first=540, pitch=600, brace=24, foot=88):
    parts = []
    upright = s3d.box("upright", w=post, d=post, h=h)
    s3d.material(upright, "painted_metal", color="#555f64")
    parts.extend(s3d.at(upright, on=s3d.grid(nx=2, ny=2, px=w, py=d)))
    for level in range(4):
        z = first + level*pitch
        deck = s3d.box("shelf", w=w, d=d+post, h=sheet)
        rails = s3d.at(s3d.box("edge_beam", w=w, d=lip, h=beam), on=s3d.grid(nx=1, ny=2, py=d), z=-beam+sheet)
        deck = s3d.join(deck, rails)
        s3d.material(deck, "painted_metal", color="#737b7d")
        parts.append(s3d.at(deck, z=z+beam-sheet))
    for z in (foot, first+pitch+beam, first+3*pitch+beam):
        cross = s3d.box("end_crossbar", w=brace, d=d, h=brace)
        s3d.material(cross, "painted_metal", color="#555f64")
        parts.extend(s3d.at(cross, on=s3d.grid(nx=2, px=w), z=z))
    diagonal = s3d.wire("end_diagonal", path=[(0,-d/2,foot),(0,d/2,first+pitch+beam)], d=brace)
    s3d.material(diagonal, "painted_metal", color="#555f64")
    placed = s3d.at(diagonal, x=-w/2)
    parts.extend([placed, s3d.transform(s3d.copy(placed), mirror="x")])
    return s3d.group("rack_frame", parts)


def bottom_trays(w=612, d=506, h=300, px=748, py=550, shift=25):
    parts = []
    for row in range(2):
        for col in range(4):
            style = 1 if (row == 0 and col in (0,3)) or (row == 1 and col == 2) else 0
            tray = tray_bin(w=w, d=d, h=h)
            load = sheet_load(w=w, d=d, h=h, style=style)
            unit = s3d.group("loaded_tray", tray, load)
            parts.append(s3d.at(unit, x=(col-1.5)*px, y=(row-0.5)*py+shift, rz=row*180))
    return s3d.group("bottom_trays", parts)


def tray_bin(w, d, h, t=10, front=140):
    base = s3d.box("tray_base", w=w, d=d, h=t)
    back = s3d.at(s3d.box("tray_back", w=w, d=t, h=h), y=d/2-t/2)
    front_wall = s3d.at(s3d.box("tray_front", w=w, d=t, h=front), y=-d/2+t/2)
    profile = s3d.poly([(-d/2,0),(d/2,0),(d/2,h),(d/6,h),(-d/2,front)])
    side = s3d.extrude("sloping_side", profile, h=t)
    side = s3d.at(side, x=-w/2, rx=90, rz=90)
    twin = s3d.transform(s3d.copy(side), mirror="x")
    base = s3d.join(base, back, front_wall, side, twin)
    s3d.material(base, "plastic", color="#687b87")
    return base


def second_trays(w=612, d=506, h=300, xs=((-1163,-385,320,1145),(-1166,-407,402,1067)), ys=((-247,-240,-230,-307),(295,296,296,267))):
    parts = []
    for row in range(2):
        for col in range(4):
            style = 0 if (row == 0 and col < 2) or (row == 1 and col == 2) else 1
            tray = tray_bin(w=w, d=d, h=h)
            load = sheet_load(w=w, d=d, h=h, style=style, count=6, pitch=100)
            parts.append(s3d.at(s3d.group("loaded_tray", tray, load), x=xs[row][col], y=ys[row][col], rz=row*180))
    return s3d.group("second_trays", parts)


def sheet_load(w, d, h, style, slab_w=90, slab_d=405, count=5, pitch=111, fill_d=100, fill_h=125, t=10):
    if style == 0:
        slabs = []
        frames = s3d.grid(nx=count, px=pitch)
        for i, frame in enumerate(frames):
            height = h-t-abs(i-(count-1)/2)*t*4
            slab = s3d.wedge("inclined_sheet", w=slab_w, d=slab_d, h=height, top=slab_w/2)
            slabs.append(s3d.at(slab, on=frame, z=t))
        load = s3d.merge(slabs)
    else:
        fill = s3d.wedge("angular_fill", w=slab_w, d=fill_d-t, h=fill_h, top=t)
        load = s3d.merge(s3d.at(fill, on=s3d.grid(nx=count, ny=4, px=pitch, py=pitch), z=t))
    s3d.material(load, "aluminium", color="#9a9d9d")
    return load


def third_trays(w=612, d=506, h=300, px=760, py=565, shift=35):
    parts = []
    for row in range(2):
        for col in range(4):
            tray = tray_bin(w=w, d=d, h=h)
            if row == 0 and col == 1:
                load = upper_load(w=w, d=d, h=h, style=0)
            elif col == 2 or (row == 1 and col == 0):
                load = divider_load(w=w, d=d, h=h)
            else:
                load = stepped_load(w=w, d=d, h=h)
            parts.append(s3d.at(s3d.group("loaded_tray", tray, load), x=(col-1.5)*px, y=(row-0.5)*py+shift, rz=row*180))
    return s3d.group("third_trays", parts)


def stepped_load(w, d, h, inset=45, layer_h=32, rise=48):
    slab = s3d.box("stacked_slab", w=w/2-inset, d=d/2, h=layer_h)
    slabs = []
    for i in range(4):
        layer = s3d.copy(slab)
        slabs.append(s3d.at(layer, x=-w/4, y=-d/5+i*inset/3, z=i*rise+inset/4))
        layer = s3d.copy(slab)
        slabs.append(s3d.at(layer, x=w/4, y=d/5+i*inset/4, z=i*rise+inset))
    s3d.delete(slab)
    load = s3d.merge(slabs)
    s3d.material(load, "aluminium", color="#a0a3a4")
    return load


def divider_load(w, d, h, t=14):
    profile = s3d.poly([(-d/3,0),(d/3,0),(d/4,h*0.8)])
    divider = s3d.extrude("triangular_partition", profile, h=t)
    divider = s3d.at(divider, rx=90, rz=90)
    load = s3d.merge(s3d.at(divider, on=s3d.grid(nx=3, px=w/3), z=t))
    s3d.material(load, "aluminium", color="#a0a3a4")
    return load


def top_trays(w=612, d=506, h=320, px=760, py=565, shift=35):
    parts = []
    for row in range(2):
        for col in range(4):
            tray = tray_bin(w=w, d=d, h=h)
            style = 0 if (row == 1 and col > 0) or (row == 0 and col == 3) else 1
            load = upper_load(w=w, d=d, h=h, style=style)
            parts.append(s3d.at(s3d.group("loaded_tray", tray, load), x=(col-1.5)*px, y=(row-0.5)*py+shift, rz=row*180))
    return s3d.group("top_trays", parts)


def upper_load(w, d, h, style, thickness=38, count=9, inset=60, sheet_d=250):
    if style == 0:
        sheet = s3d.box("stored_sheet", w=thickness, d=sheet_d, h=h-inset/3)
        load = s3d.merge(s3d.at(sheet, on=s3d.grid(nx=count, px=(w-inset*2)/(count-1)), y=d/8, z=inset/6))
    else:
        slabs = []
        for i in range(5):
            layer = s3d.box("stacked_plate", w=w-inset-i*inset/2, d=d-inset-i*inset/2, h=inset+inset/8)
            slabs.append(s3d.at(layer, x=(i%2)*inset/3, y=i*inset/4, z=i*inset))
        load = s3d.join(slabs[0], slabs[1:])
    s3d.material(load, "aluminium", color="#a0a3a4")
    return load
