import sand3d as s3d


def jar():
    body = s3d.at(jar_body(), x=1, y=0.76, z=0)
    return s3d.assembly("jar", body)


def jar_body(radius=57.4, shoulder=132, neck=51, h=174, bead_d=104, bead_wire=4):
    outline = s3d.poly([(0, 7), s3d.spline([(0, 7), (25, 5), (43, 0), (48, 2), (54, 9), (radius, 25)]), (radius, shoulder), s3d.spline([(radius, shoulder), (56, 141), (neck, 151)]), (neck, h), (0, h)])
    body = s3d.revolve("vessel", outline)
    bead = s3d.at(s3d.torus("neck_bead", d=bead_d, d_wire=bead_wire), z=155)
    upper = s3d.at(s3d.torus("neck_ring", d=bead_d, d_wire=bead_wire), z=161)
    s3d.join(body, bead, upper)
    s3d.material(body, kind="glass", color="#82978b", roughness=0.3)
    lid = s3d.at(cap(), x=0, y=0, z=168)
    return s3d.group("jar_body", body, lid)


def cap(r=54, h=18.8, inset=41, recess=1.8):
    profile = s3d.poly([(0, 0), (r-3, 0), s3d.spline([(r-3, 0), (r, 2), (r-1, 5), (r-2, 7), (r-2, h-2), (r-3, h)]), (r-7, h), (inset, h-recess), (0, h-recess)])
    lid = s3d.revolve("lid", profile)
    s3d.material(lid, kind="aluminium", color="#a4a6a3", roughness=0.45)
    return s3d.group("cap", lid)
