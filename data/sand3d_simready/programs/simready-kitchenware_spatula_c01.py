import sand3d as s3d


def paddle():
    part = s3d.at(paddle_body(), x=0, y=0, z=0.1225)
    return s3d.assembly("paddle", part)


def paddle_body(t=1.2, hole_d=3.5, hole_y=-118, sections=((-122.81,7,0.6),(-120,10,0.65),(0,10,4.4),(18,11,3.8),(30,14,1),(41,31,0.8),(45,36,1.1),(65,42.7,2.8),(73,41,3.3),(81,29,3.8),(85.29,2,4))):
    sheet = s3d.body("sheet", plan=[(y,w) for y,w,z in sections], top=[(y,z+t) for y,w,z in sections], bottom=[(y,z) for y,w,z in sections], n=6)
    sheet = s3d.hole(sheet, d=hole_d, on=(0,hole_y))
    s3d.material(sheet, "steel", color="#999999")
    return s3d.group("paddle_body", sheet)
