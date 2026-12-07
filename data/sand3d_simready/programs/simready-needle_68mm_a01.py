import sand3d as s3d


def hooked_sliver():
    band = s3d.at(tapered_band(), x=0, y=0, z=0.21)
    return s3d.assembly("hooked_sliver", band)


def tapered_band(t=1.25, center_height=0.99):
    # Measured transverse sections: axial position, thickness, planar width and bow offset, in millimetres.
    measured_sections = [
        s3d.station(z=-38.29, w=t/50, d=t/50, y=13.37),
        s3d.station(z=-32, w=0.5, d=1.9, y=4.5, n=4),
        s3d.station(z=-22, w=0.95, d=1.7, y=-3.1),
        s3d.station(z=-10, w=t, d=1.15, y=-6.7),
        s3d.station(z=3, w=t, d=1.15, y=-6.3),
        s3d.station(z=16, w=1.4, d=1.5, y=-2.2),
        s3d.station(z=25, w=1.9, d=1.7, y=5.1),
        s3d.station(z=29.37, w=1.4, d=0.65, y=10.2)]
    body = s3d.loft("band", *measured_sections)
    body = s3d.at(body, ry=90, z=center_height)
    s3d.material(body, "steel", color="#e6e6e6")
    return s3d.group("tapered_band", body)