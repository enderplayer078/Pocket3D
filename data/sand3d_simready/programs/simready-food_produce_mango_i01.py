import sand3d as s3d
import math


def pebble():
    body = s3d.at(oval_body(), x=-1.065, y=-1.314, z=0.06)
    return s3d.assembly("pebble", body)


def oval_body(h=116.5, bend=26, middle=0.45, drift=5, squareness=2.05, taper=-0.16, width_scale=0.99):
    sections = []
    sizes = [(0, 30, 20), (2.85, 66, 50), (11.12, 102, 82), (24, 131, 105), (40.25, 148, 121), (58.25, 149, 125), (76.25, 136, 115), (92.5, 113, 97), (105.38, 81, 72), (113.65, 41, 37), (h, 1, 1)]
    for z, w, d in sizes:
        t = z/h
        sections.append(s3d.station(z=z, w=w*width_scale, d=d, x=-bend*(t-middle)**2, y=drift*(middle-t), n=squareness, taper=taper))
    body = s3d.loft("stone", *sections)
    s3d.material(body, "concrete", color="#d9d6cf")
    return s3d.group("oval_body", body)
