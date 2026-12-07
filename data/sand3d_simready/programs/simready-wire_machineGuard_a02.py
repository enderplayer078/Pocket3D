import sand3d as s3d


def wire_panel():
    post = s3d.at(upright(), x=-271, y=263, z=10)
    return s3d.assembly("wire_panel", post)


def upright(w=50, d=50, h=1690):
    solid = s3d.box("post", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#888b8c")
    foot = s3d.at(foot_plate(), z=-10)
    border = s3d.at(panel_border(), x=-4, y=-300, z=165)
    return s3d.group("upright", solid, foot, border)


def foot_plate(w=151.8, d=151.8, h=11):
    solid = s3d.box("base_plate", w=w, d=d, h=h)
    s3d.material(solid, "steel", color="#888b8c")
    return s3d.group("foot_plate", solid)


def panel_border(w=36, d=600, h=1520, leg=35, t=4, yaw=-0.7):
    back = s3d.at(s3d.box("rail_back", w=w, d=d, h=t), x=-4, y=-25)
    lip = s3d.at(s3d.box("rail_lip", w=t, d=d, h=leg), x=w/2-4-t/2, y=-25)
    lower = s3d.join(back, lip)
    upper = s3d.at(s3d.copy(lower), z=h-leg)
    # The upper angle has its broad flange at the outside of the panel.
    upper = s3d.at(s3d.box("upper_back", w=w, d=d, h=t), x=-4, y=-25, z=h-t)
    upper_lip = s3d.at(s3d.box("upper_lip", w=t, d=d, h=leg), x=w/2-4-t/2, y=-25, z=h-leg)
    s3d.join(upper, upper_lip)
    edge = s3d.at(s3d.box("edge_back", w=w, d=t, h=h), x=-4, y=-25-d/2+t/2)
    edge_lip = s3d.at(s3d.box("edge_lip", w=t, d=leg, h=h), x=w/2-4-t/2, y=-25-d/2+leg/2)
    s3d.join(edge, edge_lip)
    support = s3d.at(s3d.box("support_back", w=w, d=t, h=h), x=-4, y=-25+d/2-t/2)
    support_lip = s3d.at(s3d.box("support_lip", w=t, d=leg, h=h), x=w/2-4-t/2, y=-25+d/2-leg/2)
    s3d.join(support, support_lip)
    rails = s3d.join(lower, upper, edge, support)
    rails = s3d.at(rails, rz=yaw)
    s3d.material(rails, "steel", color="#888b8c")
    mesh = s3d.at(wire_grid(), x=8, y=-26, z=18)
    return s3d.group("panel_border", rails, mesh)


def wire_grid(d=574, h=1485, wire_d=3.6, across=15, levels=38, pitch=39.2, rise=38.05, yaw=-0.7):
    vertical = s3d.cylinder("vertical_wire", d=wire_d, h=h)
    verticals = s3d.at(vertical, on=s3d.grid(nx=1, ny=across, py=pitch))
    horizontal = s3d.wire("horizontal_wire", path=[(0, -d/2, wire_d), (0, d/2, wire_d)], d=wire_d)
    horizontals = s3d.at(horizontal, on=s3d.grid(nx=levels, px=rise))
    horizontals = s3d.transform(horizontals, ry=-90, z=h/2)
    mesh = s3d.group("mesh", verticals, horizontals)
    mesh = s3d.at(mesh, rz=yaw)
    s3d.material(mesh, "steel", color="#888b8c")
    return s3d.group("wire_grid", mesh)
