import sand3d as s3d


def chocolate_bar():
    base = s3d.at(slab(), y=0.2053, z=1.549)
    return s3d.assembly("chocolate_bar", base)


def slab(w=63.88, d=131.9, h=3.55, bevel=2.2, row_pitch=30.33, first_y=-46, column_x=14, slab_y=0.2053, overlap=0.15):
    base = s3d.loft("slab", s3d.rect(w=w, d=d), s3d.at(s3d.rect(w=w-2*bevel, d=d-2*bevel), z=h))
    s3d.material(base, kind="plastic", color="#482419", roughness=0.32)
    end = s3d.at(end_portion(), x=-column_x, y=first_y-slab_y, z=h-overlap)
    end_image = s3d.transform(s3d.copy(end), mirror="x")
    inner = s3d.at(inner_portion(), x=-column_x, y=first_y+row_pitch-slab_y, z=h-overlap)
    inner_image = s3d.transform(s3d.copy(inner), mirror="x")
    middle = s3d.at(middle_portion(), x=-column_x, y=first_y+2*row_pitch-slab_y, z=h-overlap)
    middle_image = s3d.transform(s3d.copy(middle), mirror="x")
    far = s3d.at(far_portion(), x=-column_x, y=first_y+3*row_pitch-slab_y, z=h-overlap)
    far_image = s3d.transform(s3d.copy(far), mirror="x")
    return s3d.group("slab", base, end, end_image, inner, inner_image, middle, middle_image, far, far_image)


def end_portion(w=21.6, d=23.5, h=4.1, top_w=10, top_d=17.5):
    block = s3d.loft("end_portion", s3d.rect(w=w, d=d), s3d.at(s3d.rect(w=top_w, d=top_d), z=h))
    s3d.material(block, kind="plastic", color="#482419", roughness=0.32)
    return s3d.group("end_portion", block)


def inner_portion(w=21.6, d=23.5, h=4.1, top_w=10, top_d=17.5):
    block = s3d.loft("inner_portion", s3d.rect(w=w, d=d), s3d.at(s3d.rect(w=top_w, d=top_d), z=h))
    s3d.material(block, kind="plastic", color="#482419", roughness=0.32)
    return s3d.group("inner_portion", block)


def middle_portion(w=21.6, d=23.5, h=4.1, top_w=10, top_d=17.5):
    block = s3d.loft("middle_portion", s3d.rect(w=w, d=d), s3d.at(s3d.rect(w=top_w, d=top_d), z=h))
    s3d.material(block, kind="plastic", color="#482419", roughness=0.32)
    return s3d.group("middle_portion", block)


def far_portion(w=21.6, d=23.5, h=4.1, top_w=10, top_d=17.5):
    block = s3d.loft("far_portion", s3d.rect(w=w, d=d), s3d.at(s3d.rect(w=top_w, d=top_d), z=h))
    s3d.material(block, kind="plastic", color="#482419", roughness=0.32)
    return s3d.group("far_portion", block)
