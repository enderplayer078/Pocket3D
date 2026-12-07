import sand3d as s3d


def bottle():
    body = s3d.at(bottle_body(), z=0)
    return s3d.assembly("bottle", body)


def bottle_body(w=60.9, d=65.1, h=218, base_d=55, base_h=5, shoulder_z=115, shoulder_end=147, neck_d=36, neck_mid_z=177, neck_mid_d=30, mouth_d=27):
    body = s3d.loft("glass_bottle",
        s3d.station(z=0, w=base_d, d=base_d),
        s3d.station(z=base_h, w=w-1, d=w-1),
        s3d.station(z=13, w=w, d=w),
        s3d.station(z=63, w=w, d=w),
        s3d.station(z=shoulder_z, w=w, d=d),
        s3d.station(z=127, w=56, d=60),
        s3d.station(z=139, w=43, d=44),
        s3d.station(z=shoulder_end, w=neck_d, d=neck_d),
        s3d.station(z=neck_mid_z, w=neck_mid_d, d=neck_mid_d),
        s3d.station(z=h, w=mouth_d, d=mouth_d))
    s3d.material(body, "glass", color="#29422a", roughness=0.22)
    cap = s3d.at(crown_cap(), z=215.7)
    return s3d.group("bottle_body", body, cap)


def crown_cap(d=30.5, h=13, rim_r=1.5, scallops=21, scallop_d=3, skirt_h=7):
    cap = s3d.revolve("crown", [(0, 0), (d/2-rim_r, 0), (d/2-rim_r/2, rim_r), (d/2-rim_r, skirt_h-rim_r), (d/2, skirt_h), (d/2, h-rim_r*2), (d/2-rim_r, h), (0, h)])
    tool = s3d.cylinder("scallop", d=scallop_d, h=skirt_h)
    tools = s3d.at(tool, on=s3d.ring(n=scallops, r=d/2), z=rim_r)
    cap = s3d.cut(cap, tools)
    cap = s3d.fillet(cap, r=rim_r/2, edges="top")
    s3d.material(cap, "painted_metal", color="#c7aa58", roughness=0.35)
    return s3d.group("crown_cap", cap)
