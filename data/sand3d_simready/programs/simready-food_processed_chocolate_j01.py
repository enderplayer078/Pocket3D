import sand3d as s3d


def chocolate_bar():
    slab = s3d.at(molded_slab(), x=-3.321, z=0.03)
    return s3d.assembly("chocolate_bar", slab)


def molded_slab(w=88, h=174.6, back=7.3, rear=-5.8, rise=4.7, root=1.0, bevel=32.5, nx=4, nz=6):
    base = s3d.box("backing", w=w, d=back, h=h)
    base = s3d.at(base, y=rear + back / 2)
    block = s3d.extrude("square", s3d.rect(w=w / nx, d=h / nz), h=rise, taper=bevel)
    blocks = s3d.at(block, on=s3d.grid(nx=nx, ny=nz, px=w / nx, py=h / nz, on=s3d.Frame(origin=(0, root, h / 2), normal=(0, 1, 0), up=(0, 0, 1))))
    base = s3d.join(base, blocks)
    s3d.material(base, kind="plastic", color="#482519", roughness=0.38)
    return s3d.group("molded_slab", base)
