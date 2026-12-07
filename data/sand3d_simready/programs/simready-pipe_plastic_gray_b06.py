import sand3d as s3d


def tube_bundle():
    tubes = s3d.at(packed_tubes(), y=5, z=29)
    return s3d.assembly("tube_bundle", tubes)


def packed_tubes(diameter=153, bore=144, length=6810):
    tubes = []
    for count, pitch, center, height in ((6, 154.4, -3, 76.5), (5, 156, 1, 215), (4, 164, -2, 361)):
        tube = s3d.tube("tube", d=diameter, d_in=bore, h=length)
        row = s3d.at(tube, on=s3d.grid(nx=count, px=pitch), y=length / 2, z=height, rx=90)
        row = s3d.transform(row, x=center)
        s3d.material(row, kind="steel", color="#858989")
        tubes.append(row)
    hoops = s3d.at(retaining_hoops(), y=-5, z=-29)
    return s3d.group("packed_tubes", *tubes, hoops)


def retaining_hoops(w=986, h=508.2, thickness=23, depth=45, positions=(-2749, -1641, -494, 566, 1674, 2822)):
    bands = []
    for position in positions:
        band = s3d.extrude("square_band", s3d.rect(w=w, d=h), h=depth)
        opening = s3d.extrude("opening", s3d.rect(w=w-2*thickness, d=h-2*thickness), h=depth*2, both=True)
        band = s3d.cut(band, opening)
        band = s3d.at(band, y=position+depth/2, z=h/2, rx=90)
        s3d.material(band, kind="steel", color="#777c7c")
        bands.append(band)
    return s3d.group("retaining_hoops", *bands)