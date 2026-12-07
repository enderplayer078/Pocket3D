import sand3d as s3d


def canister():
    body_placed = s3d.at(body(), z=0.35)
    return s3d.assembly("canister", body_placed)


def body(d=82.64, h=198, rim=2, recess=9.5, foot_r=35, inner_r=19):
    profile = s3d.poly([(foot_r, 0), (d / 2 - rim, 0), (d / 2, rim), (d / 2, h - rim), (d / 2 - rim, h), (0, h), (0, recess), (inner_r, recess), (foot_r - rim, rim)], fillet=0.7)
    shell = s3d.revolve("body", profile)
    s3d.material(shell, "painted_metal", color="#b9bec1", roughness=0.32)
    top_placed = s3d.at(top(), z=195.95)
    return s3d.group("body_group", shell, top_placed)


def top(d=79.8, neck_d=73.5, face_d=69.5, h=50.3, ring_h=7.7, groove=1.5):
    profile = s3d.poly([(0, 0), (d / 2 - groove, 0), (d / 2, groove), (d / 2, ring_h - groove), (d / 2 - groove, ring_h), (neck_d / 2, ring_h), (face_d / 2, h), (0, h)], fillet=0.6)
    cap = s3d.revolve("top", profile)
    s3d.material(cap, "plastic", color="#b9bec1", roughness=0.36)
    return s3d.group("top_group", cap)
