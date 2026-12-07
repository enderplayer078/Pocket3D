import sand3d as s3d


def layered_block():
    placed = s3d.at(body(), x=0, y=0, z=2)
    return s3d.assembly("layered_block", placed)


def body(w=152.4, d=305, h=153, radius=1.4, joint_z=53, joint_pitch=46, joint_h=1, joint_depth=0.65, channel_w=19, channel_x=8, channel_depth=0.7):
    block = s3d.box("body", w=w, d=d, h=h)
    block = s3d.fillet(block, r=radius)
    for height in (joint_z, joint_z + joint_pitch):
        outer = s3d.box("joint_tool", w=w+joint_h, d=d+joint_h, h=joint_h)
        inner = s3d.box("joint_core", w=w-2*joint_depth, d=d-2*joint_depth, h=joint_h*3)
        inner = s3d.at(inner, z=-joint_h)
        tool = s3d.cut(outer, inner)
        block = s3d.cut(block, s3d.at(tool, z=height))
    block = s3d.pocket(block, s3d.rect(w=channel_w, d=d), depth=channel_depth, on=block.face("top").move(x=channel_x))
    s3d.material(block, kind="plastic", color="#777976", roughness=0.65)
    return s3d.group("body", block)
