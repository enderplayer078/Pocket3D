import sand3d as s3d


def segmented_slab():
    slab = s3d.at(gridded_slab(), x=0, y=0, z=0.0315)
    return s3d.assembly("segmented_slab", slab)


def gridded_slab(w=63.52, d=127, h=6.619, base_h=3.2, nx=4, ny=5, shoulder=1.65):
    base = s3d.box("continuous_base", w=w, d=d, h=base_h)
    crown = s3d.loft("block", s3d.station(z=base_h-0.1, w=w/nx, d=d/ny, n=40), s3d.station(z=h, w=w/nx-2*shoulder, d=d/ny-2*shoulder, n=40))
    crowns = s3d.at(crown, on=s3d.grid(nx=nx, ny=ny, px=w/nx, py=d/ny))
    slab = s3d.join(base, crowns)
    s3d.material(slab, "plastic", color="#808080")
    return s3d.group("gridded_slab", slab)
