import sand3d as s3d


def socket_plate():
    plate = s3d.at(outer_plate(), x=1.075, y=1.15, z=0.36)
    inset = s3d.at(socket_inset(), x=1.075, y=1.25, z=19.2)
    return s3d.assembly("socket_plate", plate, inset)


def outer_plate(w=65.82, d=4, h=106.7, r=5, opening_w=45.5, opening_h=67.5):
    solid = s3d.extrude("plate", s3d.rect(w=w, d=h, r=r), h=d)
    solid = s3d.pocket(solid, s3d.rect(w=opening_w, d=opening_h), on=solid.face("top"))
    solid = s3d.at(solid, rx=90, y=d/2, z=h/2)
    s3d.material(solid, "plastic", color="#e6e3dc")
    return s3d.group("outer_plate", solid)


def socket_inset(w=45, d=2.3, h=69, face_w=43, face_h=65, slot_pitch=12, row_pitch=38.5, slot_w=2.4, slot_h=7.5, slot_z=20.5, ground_d=5.5, ground_z=9, side_pitch=28, side_w=5.5, side_h=12, side_z=35.8, front_y=2.1, rear_x=-0.075, rear_y=-7.4, upper_z=45.8, lower_z=6.8, middle_y=-4.2, middle_z=29.8):
    solid = s3d.extrude("insert", s3d.rect(w=face_w, d=face_h), h=d)
    rim = s3d.extrude("rim", s3d.rect(w=w, d=h), h=1)
    rim = s3d.pocket(rim, s3d.rect(w=face_w, d=face_h), on=rim.face("top"))
    solid = s3d.join(solid, rim)
    slots = s3d.at(s3d.extrude("slot_cut", s3d.rect(w=slot_w, d=slot_h), h=d*2), on=s3d.grid(nx=2, ny=2, px=slot_pitch, py=row_pitch), y=slot_z+row_pitch/2-h/2, z=-d/2)
    solid = s3d.cut(solid, slots)
    solid = s3d.hole(solid, d=ground_d, on=s3d.grid(nx=1, ny=2, py=row_pitch).move(y=ground_z+row_pitch/2-h/2))
    sides = s3d.at(s3d.extrude("side_cut", s3d.rect(w=side_w, d=side_h), h=d*2), on=s3d.grid(nx=2, px=side_pitch), y=side_z-h/2, z=-d/2)
    solid = s3d.cut(solid, sides)
    solid = s3d.at(solid, rx=90, y=front_y, z=h/2)
    s3d.material(solid, "plastic", color="#e6e3dc")
    upper = s3d.at(upper_rear_cluster(), x=rear_x, y=rear_y, z=upper_z)
    lower = s3d.at(lower_rear_cluster(), x=rear_x, y=rear_y, z=lower_z)
    middle = s3d.at(middle_rear_housings(), x=rear_x, y=middle_y, z=middle_z)
    return s3d.group("socket_inset", solid, upper, lower, middle)


def upper_rear_cluster(w=16, d=16.2, h=17, pitch=12, block_w=4.4, block_d=7, block_h=8, blade_w=2, blade_d=5, collar_d=5.8, bore=3.8, pin_d=3, pin_h=3):
    blocks = s3d.at(s3d.box("blocks", w=block_w, d=block_d, h=block_h), on=s3d.grid(nx=2, px=pitch), y=d/2-block_d/2, z=h-block_h)
    blades = s3d.at(s3d.box("blades", w=blade_w, d=blade_d, h=block_h-1), on=s3d.grid(nx=2, px=pitch), y=d/2-block_d-blade_d/2+1, z=h-block_h)
    collar = s3d.at(s3d.tube("collar", d=collar_d, d_in=bore, h=d-pin_h), rx=90, y=d/2, z=2)
    pin = s3d.at(s3d.cylinder("pin", d=pin_d, h=pin_h), rx=90, y=-d/2+pin_h, z=2)
    solid = s3d.merge(blocks, blades, collar, pin)
    s3d.material(solid, "plastic", color="#dedbd2")
    return s3d.group("upper_rear_cluster", solid)


def lower_rear_cluster(w=16, d=16.2, h=18):
    solid = upper_rear_cluster(w=w, d=d, h=h)
    return s3d.group("lower_rear_cluster", solid)


def middle_rear_housings(w=33, d=9, h=12, wall=1, pitch=28):
    block = s3d.box("housing", w=w-pitch, d=d, h=h)
    tool = s3d.at(s3d.box("cavity", w=w-pitch-2*wall, d=d, h=h-2*wall), y=wall, z=wall)
    block = s3d.cut(block, tool)
    blocks = s3d.at(block, on=s3d.grid(nx=2, px=pitch))
    s3d.material(blocks, "plastic", color="#dedbd2")
    return s3d.group("middle_rear_housings", blocks)
