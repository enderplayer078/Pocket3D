import sand3d as s3d


def paddle():
    head = s3d.at(paddle_head(), y=79, z=1.4)
    return s3d.assembly("paddle", head)


def paddle_head(w=46, d=84, h=3.8, neck=18, tip=25):
    shoulder = (w-neck)/2
    outline = s3d.poly([s3d.arc(center=(-w/2,-d/2), r=shoulder, start=0, end=90), (-w/2,d/2-tip), s3d.arc(center=(-w/2+tip,d/2-tip), r=tip, start=180, end=90), (w/2,d/2), (w/2,-d/2+shoulder), s3d.arc(center=(w/2,-d/2), r=shoulder, start=90, end=180)])
    blade = s3d.extrude("blade", outline, h=h)
    s3d.material(blade, "steel", color="#999b9d")
    handle = s3d.at(flat_handle(), y=-134, z=-0.2)
    return s3d.group("paddle_head", blade, handle)


def flat_handle(w=18, d=194, h=4, hole_w=8, hole_l=19, hole_y=-72):
    handle = s3d.extrude("handle", s3d.rect(w=w, d=d, r=1), h=h)
    s3d.pocket(handle, s3d.rect(w=hole_w, d=hole_l, r=1), on=handle.face("top").move(y=hole_y))
    s3d.material(handle, "steel", color="#999b9d")
    return s3d.group("flat_handle", handle)
