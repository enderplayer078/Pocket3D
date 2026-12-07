import sand3d as s3d


def rack():
    base = s3d.at(bottom_shelf(), z=36)
    p = s3d.at(end_post(), x=381, y=-943)
    pi = s3d.transform(s3d.copy(p), mirror="x")
    q = s3d.at(opposite_end_post(), x=381, y=943)
    qi = s3d.transform(s3d.copy(q), mirror="x")
    a = s3d.at(lower_middle_shelf(), z=736)
    b = s3d.at(upper_middle_shelf(), z=1436)
    c = s3d.at(top_shelf(), z=2136)
    return s3d.assembly("rack", base, p, pi, q, qi, a, b, c)


def bottom_shelf(w=820, d=1944, h=76, t=10, rod=15, pitch=89, cross_pitch=200):
    rim = shelf_frame(w=w, d=d, h=h, t=t, rod=rod, pitch=pitch, cross_pitch=cross_pitch)
    return s3d.group("bottom_shelf", rim)


def shelf_frame(w, d, h, t, rod, pitch, cross_pitch):
    rim = s3d.box("rim", w=w, d=d, h=h)
    tool = s3d.at(s3d.box("opening", w=w-2*t, d=d-2*t, h=h+2*t), z=-t)
    rim = s3d.cut(rim, tool)
    longs = s3d.at(s3d.box("long_grid", w=rod, d=d-t, h=rod), on=s3d.grid(nx=9, px=pitch), z=h-rod*2)
    crosses = s3d.at(s3d.box("cross_grid", w=w-t, d=t, h=30), on=s3d.grid(nx=1, ny=9, py=cross_pitch), z=h-36)
    rim = s3d.join(rim, longs, crosses)
    s3d.material(rim, "steel", color="#888b8d")
    return rim


def end_post(w=74, d=76, h=2246, t=12):
    post = folded_post(w=w, d=d, h=h, t=t)
    return s3d.group("end_post", post)


def folded_post(w, d, h, t):
    outline = s3d.poly([(-w/2,-d/2),(w/2,-d/2),(w/2,d/2),(w/2-t,d/2),(w/2-t,-d/2+t),(-w/2,-d/2+t)])
    post = s3d.extrude("angle_post", outline, h=h)
    s3d.material(post, "steel", color="#888b8d")
    return post


def opposite_end_post(w=74, d=76, h=2246, t=12):
    post = s3d.transform(folded_post(w=w, d=d, h=h, t=t), mirror="y")
    return s3d.group("opposite_end_post", post)


def lower_middle_shelf(w=820, d=1944, h=76, t=10, rod=15, pitch=89, cross_pitch=200):
    rim = shelf_frame(w=w, d=d, h=h, t=t, rod=rod, pitch=pitch, cross_pitch=cross_pitch)
    return s3d.group("lower_middle_shelf", rim)


def upper_middle_shelf(w=820, d=1944, h=76, t=10, rod=15, pitch=89, cross_pitch=200):
    rim = shelf_frame(w=w, d=d, h=h, t=t, rod=rod, pitch=pitch, cross_pitch=cross_pitch)
    return s3d.group("upper_middle_shelf", rim)


def top_shelf(w=820, d=1944, h=76, t=10, rod=15, pitch=89, cross_pitch=200):
    rim = shelf_frame(w=w, d=d, h=h, t=t, rod=rod, pitch=pitch, cross_pitch=cross_pitch)
    return s3d.group("top_shelf", rim)
