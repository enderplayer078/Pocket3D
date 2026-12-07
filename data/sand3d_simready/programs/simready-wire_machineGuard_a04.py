import sand3d as s3d


def fence():
    frame = s3d.at(panel_frame(), x=-852.7, y=33.6, z=175.5)
    post = s3d.at(support_post(), x=-852.7, y=-866.4, z=10.5)
    mesh = s3d.at(wire_grid(), x=-860.7, y=58.6, z=210.5)
    return s3d.assembly("fence", frame, post, mesh)


def panel_frame(w=40, d=1850, h=1520, rail=35, t=4, middle=25):
    bottom = s3d.box("bottom_flange", w=w, d=d, h=t)
    lip = s3d.at(s3d.box("bottom_lip", w=t, d=d, h=rail), x=-(w-t)/2)
    bottom = s3d.join(bottom, lip)
    top = s3d.at(s3d.copy(bottom), z=h-rail)
    uprights = []
    for y in (-(d-rail)/2, middle, (d-rail)/2):
        web = s3d.at(s3d.box("upright_web", w=t, d=rail, h=h), x=-(w-t)/2, y=y)
        flange = s3d.at(s3d.box("upright_flange", w=w, d=t, h=h), y=y+(rail-t)/2)
        uprights.append(s3d.join(web, flange))
    solid = s3d.join(bottom, top, uprights)
    s3d.material(solid, "steel", color="#888b89")
    return s3d.group("panel_frame", solid)


def support_post(w=50, d=50, h=1690):
    solid = s3d.box("post", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#888b89")
    plate = s3d.at(foot_plate(), z=-10)
    return s3d.group("support_post", solid, plate)


def foot_plate(w=150, d=150, h=11):
    solid = s3d.box("plate", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#888b89")
    return s3d.group("foot_plate", solid)


def wire_grid(d=1763, h=1485, wire=3.6, py=39.17, pz=38.03, ny=46, nz=40):
    vertical = s3d.cylinder("vertical_wire", d=wire, h=h)
    vertical = s3d.at(vertical, on=s3d.grid(nx=1, ny=ny, py=py), x=-wire/2)
    horizontal = s3d.cylinder("horizontal_wire", d=wire, h=d)
    frame = s3d.Frame(origin=(wire/2, d/2, h/2), normal=(0,-1,0), up=(0,0,1))
    horizontal = s3d.at(horizontal, on=s3d.grid(nx=1, ny=nz, py=pz, on=frame))
    mesh = s3d.group("mesh", vertical, horizontal)
    s3d.material(mesh, "steel", color="#888b89")
    return s3d.group("wire_grid", mesh)
