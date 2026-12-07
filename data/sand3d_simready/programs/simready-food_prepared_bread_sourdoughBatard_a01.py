import sand3d as s3d


def loaf():
    placed = s3d.at(crust(), x=-0.3, z=0.5)
    return s3d.assembly("loaf", placed)


def crust(w=154.5, d=99.19, h=81, n=2.2, crown_x=-3, lean=1, yaw=-3, split_d=8, taper=-0.1, heel_depth=51, shoulder=76, upper_n=2.1):
    spread = lean + taper * taper
    skin = s3d.loft("crust", s3d.station(z=0, w=120/spread, d=split_d, n=n, taper=taper), s3d.station(z=5, w=138/spread, d=heel_depth, y=-lean, n=n, taper=taper), s3d.station(z=10, w=149/spread, d=67, y=-lean, n=n, taper=taper), s3d.station(z=25, w=w/spread, d=90, y=-lean, n=n, taper=taper), s3d.station(z=40, w=144/spread, d=d, n=upper_n, taper=taper), s3d.station(z=54, w=126/spread, d=93, x=crown_x, y=lean, n=upper_n, taper=taper), s3d.station(z=68, w=97/spread, d=78, x=crown_x, y=lean, n=upper_n, taper=taper), s3d.station(z=shoulder, w=60/spread, d=heel_depth, x=crown_x, y=4, n=2, taper=taper), s3d.station(z=h, w=split_d, d=split_d, x=crown_x, y=split_d, n=2))
    skin = s3d.at(skin, rz=yaw)
    groove = s3d.wire("crown_split", s3d.spline([(-65,-4,heel_depth),(-35,-10,73),(15,-15,shoulder),(55,-20,54)]), d=split_d)
    skin = s3d.cut(skin, groove)
    s3d.material(skin, "plastic", color="#b77538", roughness=0.85)
    return s3d.group("crust", skin)
