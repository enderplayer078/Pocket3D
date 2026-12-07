import sand3d as s3d


def capped_frame():
    base = s3d.at(square_frame(), x=0, y=0, z=0)
    cap = s3d.at(angular_cap(), x=1705, y=-1544, z=780)
    twin = s3d.transform(s3d.copy(cap), mirror="x")
    rear = s3d.at(corner_cap(), x=1705, y=1544, z=780)
    rear_twin = s3d.transform(s3d.copy(rear), mirror="x")
    return s3d.assembly("capped_frame", base, cap, twin, rear, rear_twin)


def square_frame(w=3996, opening=2670, r=580, inner_r=120, top=312, shoulder=195, low=70, foot_w=240, foot_h=135, pad_w=240, pad_d=430, pad_h=126, pad_x=1705, pad_y=1544, wall=24):
    outer = s3d.loft("frame", s3d.at(s3d.rect(w-370, w-370, r=r-185), z=low), s3d.at(s3d.rect(w-24, w-24, r=r), z=shoulder), s3d.at(s3d.rect(w, w, r=r), z=top-48), s3d.at(s3d.rect(w-192, w-192, r=r-96), z=top))
    tool = s3d.loft("opening", s3d.at(s3d.rect(opening+340, opening+340, r=inner_r), z=low-1), s3d.at(s3d.rect(opening+22, opening+22, r=inner_r), z=shoulder), s3d.at(s3d.rect(opening, opening, r=inner_r), z=top-48), s3d.at(s3d.rect(opening+180, opening+180, r=inner_r), z=top+1))
    body = s3d.cut(outer, tool)
    foot = s3d.extrude("lower_rails", s3d.rect(w-460, w-460, r=r-230), h=foot_h)
    foot = s3d.pocket(foot, s3d.rect(w-460-2*foot_w, w-460-2*foot_w, r=inner_r), on=foot.face("top"))
    body = s3d.join(body, foot)
    cavity = s3d.extrude("rail_cavity", s3d.rect(w-460-2*wall, w-460-2*wall, r=r-230-wall), h=foot_h-2*wall)
    cavity = s3d.pocket(cavity, s3d.rect(w-460-2*foot_w+2*wall, w-460-2*foot_w+2*wall, r=inner_r+wall), on=cavity.face("top"))
    body = s3d.cut(body, s3d.at(cavity,z=wall))
    pads = s3d.at(s3d.extrude("corner_pad", s3d.rect(pad_w, pad_d, chamfer=pad_w/12), h=pad_h, taper=6), on=s3d.grid(nx=2, ny=2, px=2*pad_x, py=2*pad_y), z=top-1)
    body = s3d.join(body, pads)
    s3d.material(body, "painted_metal", color="#888985")
    return s3d.group("square_frame", body)


def angular_cap(w=476, d=424, h=234, tilt=14, bottom_w=230, bottom_d=350):
    outline = s3d.poly([(-w/2,-d/4),(-w/3,-d/2),(w/2,-d/2),(w/2,d/3),(w/3,d/2),(-w/2,d/2)])
    cap = s3d.loft("cap_facets", s3d.at(s3d.rect(bottom_w,bottom_d), z=0), s3d.at(outline, z=h-w/2*0.25, ry=-tilt))
    s3d.material(cap, "painted_metal", color="#888985")
    return s3d.group("angular_cap", cap)


def corner_cap(w=490, d=430, h=186, waist=100, bottom_w=230, bottom_d=350):
    outline = s3d.poly([(-w/2,-d/3),(-w/3,-d/2),(w/3,-d/2),(w/2,-d/4),(w/2,d/3),(-w/3,d/2)])
    lower = s3d.loft("lower_facets", s3d.at(s3d.rect(bottom_w,bottom_d), z=0), s3d.at(outline,z=waist))
    upper = s3d.loft("roof_facets", s3d.at(outline,z=waist), s3d.at(s3d.rect(w/12,d/12),z=h))
    cap = s3d.join(lower, upper)
    s3d.material(cap, "painted_metal", color="#888985")
    return s3d.group("corner_cap", cap)
