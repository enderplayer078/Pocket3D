import sand3d as s3d


def mesh_guard():
    post = s3d.at(upright(), x=-564.3, y=554.8, z=11.5)
    foot = s3d.at(foot_plate(), x=-564.3, y=554.8, z=0.5)
    panel = s3d.at(panel_frame(), x=-569.3, y=-69.2, z=175.5)
    return s3d.assembly("mesh_guard", post, foot, panel)


def upright(w=50, d=50, h=1689):
    solid = s3d.box("upright", w=w, d=d, h=h)
    s3d.material(solid, "painted_metal", color="#858887")
    return s3d.group("upright_group", solid)


def foot_plate(w=150.3, d=150, h=11):
    solid = s3d.box("foot_plate", w=w, d=d, h=h)
    s3d.material(solid, "painted_metal", color="#858887")
    return s3d.group("foot_plate_group", solid)


def panel_frame(w=40, d=1198, h=1517, rail=35, wall=4):
    solid = s3d.box("perimeter", w=w, d=d, h=h)
    tool = s3d.at(s3d.box("opening", w=w+wall, d=d-2*rail, h=h-2*rail), z=rail)
    solid = s3d.cut(solid, tool)
    recess = s3d.at(s3d.box("angle_recess", w=w, d=d-2*wall, h=h-2*wall), x=-wall, z=wall)
    solid = s3d.cut(solid, recess)
    s3d.material(solid, "painted_metal", color="#858887")
    mesh = s3d.at(wire_mesh(), x=9.3, z=33)
    return s3d.group("panel_frame_group", solid, mesh)


def wire_mesh(w=7, d=1160, h=1451, diameter=3.5, vertical_pitch=39.1, horizontal_pitch=38, vertical_count=28, horizontal_count=38):
    vertical = s3d.cylinder("vertical_wire", d=diameter, h=h)
    vertical = s3d.at(vertical, on=s3d.grid(nx=1, ny=vertical_count, py=vertical_pitch))
    horizontal = s3d.wire("horizontal_wire", path=[(-d/2,0,0),(d/2,0,0)], d=diameter)
    frames = s3d.grid(nx=1, ny=horizontal_count, py=horizontal_pitch, on=s3d.Frame(origin=(diameter/2,0,h/2), normal=(1,0,0), up=(0,0,1)))
    horizontal = s3d.at(horizontal, on=frames)
    s3d.material(vertical, "steel", color="#878a89")
    s3d.material(horizontal, "steel", color="#878a89")
    return s3d.group("wire_mesh_group", vertical, horizontal)
