import sand3d as s3d


def croissant():
    body = s3d.at(pastry_body(), x=0.3, z=0.1)
    return s3d.assembly("croissant", body)


def pastry_body(n=2.5, taper=0.25, width_factor=1.04, tip_lift=4, seam_d=2.8):
    sections = []
    seam_frames = []
    for x, width, height, bow in [(-72.5, 10, 12, -16), (-60, 42, 29, -10), (-40, 64, 43, -2), (-8, 88, 55, 0), (25, 67, 43, 1), (55, 44, 27, -8), (72.5, 5, 5, -17)]:
        lift = tip_lift * (abs(x) / 72.5) ** 6
        section_n = n - 0.5 * (abs(x) / 72.5) ** 6
        sections.append(s3d.station(z=x, w=width / width_factor, d=height, x=bow, y=height / 2 + lift, n=section_n, taper=taper))
        if width > height:
            seam_frames.append(s3d.Frame(origin=(x + (width / 6 if x < 0 else 0), bow, height / 2 + lift), normal=(1, -0.15, -0.2)))
    body = s3d.loft("dough", *sections)
    body = s3d.at(body, rx=90, rz=90)
    seams = []
    for frame in seam_frames:
        seams.append(band_seam(body=body, frame=frame, seam_d=seam_d))
    body = s3d.cut(body, *seams)
    s3d.material(body, "plastic", color="#ba793d", roughness=0.85)
    return s3d.group("pastry_body", body)


def band_seam(body, frame, seam_d):
    guide = s3d.split(s3d.copy(body), frame=frame)
    tool = s3d.wire("rounded_seam", path=guide.edge("cut"), d=seam_d)
    s3d.delete(guide)
    return tool
