import sand3d as s3d
import math


def loop_rod():
    shaft_placed = s3d.at(shaft(), x=31.86, y=47, z=0)
    return s3d.assembly("loop_rod", shaft_placed)


def shaft(diameter=4, length=420.64, loop_y=-223.9, loop_z=0.08):
    rod = s3d.at(s3d.cylinder("rod", d=diameter, h=length), y=-length / 2, z=diameter / 2, rx=-90)
    s3d.material(rod, "steel", color="#888888")
    loop_placed = s3d.at(loop(), y=loop_y, z=loop_z)
    return s3d.group("shaft_group", rod, loop_placed)


def loop(diameter=45.07, wire_d=4, height=33.52, tilt=47):
    ring = s3d.torus("loop", d=diameter-wire_d, d_wire=wire_d)
    ring = s3d.at(ring, rx=-tilt, y=-wire_d / 2 * math.sin(math.radians(tilt)), z=height / 2 - wire_d / 2 * math.cos(math.radians(tilt)))
    s3d.material(ring, "steel", color="#888888")
    return s3d.group("loop_group", ring)
