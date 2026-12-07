import sand3d as s3d


def vent_grille():
    frame = s3d.at(outer_frame(), z=32)
    skirt = s3d.at(lower_body(), z=-1.2)
    insert = s3d.at(grille(), z=3.5)
    return s3d.assembly("vent_grille", frame, skirt, insert)


def outer_frame(w=191.1, d=203.6, h=15, r=17, opening_w=167, opening_d=180, t=2):
    base = s3d.extrude("rim_base", s3d.rect(w, d, r=r), h=h)
    base = s3d.cut(base, s3d.at(s3d.extrude("opening", s3d.rect(opening_w, opening_d, r=t), h=h+t), z=-t/2))
    groove = s3d.extrude("groove", s3d.rect(w-t*2, d-t*2, r=r-t), h=t)
    groove = s3d.cut(groove, s3d.at(s3d.extrude("groove_inside", s3d.rect(w-t*4, d-t*4, r=r-t*2), h=t*2), z=-t/2))
    base = s3d.cut(base, s3d.at(groove, z=h-t))
    s3d.material(base, "plastic", color="#606362")
    return s3d.group("outer_frame", base)


def lower_body(w=169, d=182, h=34.4, t=1.5, r=4, bottom=4.7, pitch=58):
    skirt = s3d.extrude("skirt", s3d.rect(w, d, r=r), h=h-bottom)
    skirt = s3d.cut(skirt, s3d.at(s3d.extrude("inside", s3d.rect(w-t*2, d-t*2, r=r-t), h=h), z=-t))
    skirt = s3d.at(skirt, z=bottom)
    tabs = s3d.at(s3d.box("tabs", t*3, t*3, h/2), on=s3d.grid(nx=2, ny=2, px=w-t*3, py=pitch))
    ends = s3d.at(s3d.box("end_walls", w-r*2, t*2, bottom*2), on=s3d.grid(nx=1, ny=2, py=d-t*2))
    s3d.material(skirt, "plastic", color="#606362")
    s3d.material(tabs, "plastic", color="#606362")
    s3d.material(ends, "plastic", color="#606362")
    return s3d.group("lower_body", skirt, tabs, ends)


def grille(w=167, d=180, height=46.5, wave_h=42.5, pitch=9.4, t=1, count=17, divider_pitch=58):
    a = pitch/2
    b = pitch/3
    c = t
    outline = s3d.poly([(-a,wave_h),(-b,wave_h-t),(-c,t*2),(0,0),(c,t*2),(b,wave_h-t),(a,wave_h),(a,wave_h-t),(b+t,wave_h-t*2),(c+t,t),(0,-t),(-c-t,t),(-b-t,wave_h-t*2),(-a,wave_h-t)], fillet=t/3)
    fold = s3d.extrude("fold", outline, h=d)
    fold = s3d.at(fold, rx=90, y=d/2)
    folds = s3d.at(fold, on=s3d.grid(nx=count, px=pitch))
    dividers = s3d.at(s3d.box("divider", w, t*2, height-t), on=s3d.grid(nx=1, ny=2, py=divider_pitch))
    border = s3d.extrude("insert_border", s3d.rect(w, d, r=t*2), h=height)
    border = s3d.cut(border, s3d.at(s3d.box("border_inside", w-t*6, d-t*4, height+t*2), z=-t))
    s3d.material(folds, "plastic", color="#606362")
    s3d.material(dividers, "plastic", color="#606362")
    s3d.material(border, "plastic", color="#606362")
    return s3d.group("grille", folds, dividers, border)
