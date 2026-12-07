import sand3d as s3d


def serving_fork():
    placed = s3d.at(fork(), x=18.06, y=18.98, z=0)
    return s3d.assembly("serving_fork", placed)


def fork(sections=((-150,54,3,14),(-109,54,6,5),(-84,46,7,4),(-31,17,8,6),(26,22,13,7),(81,24,15,8),(131,18,12,9),(150,7,3,9)), slot_w=8, slot_x=10.5, slot_end=-96):
    profiles = [s3d.station(z=-y, w=w, d=t, y=c, n=slot_w if y < sections[2][0] else 2.4) for y,w,t,c in reversed(sections)]
    solid = s3d.at(s3d.loft("continuous_fork", *profiles), rx=90)
    slot = s3d.extrude("slot", s3d.rect(w=slot_w, d=sections[-1][0], r=slot_w/2), h=sections[5][2]*2)
    slot = s3d.at(slot, x=slot_x, y=slot_end-sections[-1][0]/2)
    other = s3d.transform(s3d.copy(slot), mirror="x")
    solid = s3d.cut(solid, slot, other)
    solid = s3d.hole(solid, d=sections[1][2], on=(0,sections[-1][0]-sections[-1][3]))
    s3d.material(solid, kind="steel", color="#e6e6e6")
    return s3d.group("fork", solid)
