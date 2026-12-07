import sand3d as s3d


def capped_bar():
    # Measured body centre and cap base positions; caps reflect about the body's centre.
    center = -0.84
    body = s3d.at(bar(), x=center, z=0.03)
    cap = s3d.at(end_cap(), x=-58.44, z=0.67)
    twin = s3d.transform(s3d.copy(cap), mirror="x", x=2*center)
    return s3d.assembly("capped_bar", body, cap, twin)


def bar(w=111.7, d=13.14, h=12.79, n=3.2):
    solid = s3d.extrude("bar", s3d.superellipse(w=h, d=d, n=n), h=w)
    solid = s3d.at(solid, x=-w/2, z=h/2, ry=90)
    s3d.material(solid, "plastic", color="#55585a")
    return s3d.group("bar", solid)


def end_cap(w=4.5, d=11.7, h=11.5, n=3.6, rim_w=1.0, rim_d=12.3, rim_h=12.1):
    solid = s3d.extrude("cap", s3d.superellipse(w=h, d=d, n=n), h=w)
    solid = s3d.at(solid, x=-w/2, z=h/2, ry=90)
    rim = s3d.extrude("shoulder_rim", s3d.superellipse(w=rim_h, d=rim_d, n=n), h=rim_w)
    rim = s3d.at(rim, x=w/2-rim_w, z=h/2, ry=90)
    solid = s3d.join(solid, rim)
    s3d.material(solid, "plastic", color="#494c4e")
    return s3d.group("end_cap", solid)
