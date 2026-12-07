import sand3d as s3d


def dropper_bottle():
    base = s3d.at(bottle(), z=0.3)
    lid = s3d.at(cap(), z=44)
    return s3d.assembly("dropper_bottle", base, lid)


def bottle(r=25, base=5.7, side=33, shoulder=42, neck=54, inner=21, bore=13, rim=17, round_r=2):
    profile = s3d.poly([(0, 0), (r-round_r, 0), s3d.tangent_arc(to=(r, round_r)), (r, side), s3d.spline([(r, side), (r-1, side+4), (rim, shoulder)]), (rim, neck), (bore, neck), (bore, shoulder), (inner, side), (inner, base+round_r), s3d.tangent_arc(to=(inner-round_r, base)), (0, base)])
    solid = s3d.revolve("glass_bottle", profile)
    s3d.material(solid, "glass", color="#643719")
    return s3d.group("bottle", solid)


def cap(r=18, h=25, barrel=10, wall=1.5, ceiling=4, neck_r=16, bead=2, pitch=5):
    solid = s3d.at(s3d.cylinder("cap_barrel", d=r*2, h=h-barrel), z=barrel)
    s3d.fillet(solid, r=1, edges="top")
    tool = s3d.cylinder("cap_cavity", d=(r-wall)*2, h=h-ceiling)
    solid = s3d.cut(solid, tool)
    band = s3d.revolve("neck_bands", s3d.poly([(neck_r-wall, 0), (neck_r+bead, 0), (neck_r+bead, bead/2), (neck_r, bead), (neck_r, pitch), (neck_r+bead/2, pitch+bead/2), (neck_r, pitch+bead), (neck_r, barrel+wall), (neck_r-wall, barrel+wall)]))
    solid = s3d.join(solid, band)
    s3d.material(solid, "plastic", color="#181818")
    bulb = s3d.at(dropper_bulb(), z=23.7)
    return s3d.group("cap", solid, bulb)


def dropper_bulb(r=8, foot=9, h=24.6, dome=7, flare=3):
    profile = s3d.poly([(0, 0), (foot, 0), (foot, flare/2), s3d.spline([(foot, flare/2), (r, flare), (r, h-dome)]), s3d.spline([(r, h-dome), (r-1, h-3), (r/2, h-0.5), (0, h)]), (0, 0)])
    solid = s3d.revolve("rubber_bulb", profile)
    s3d.material(solid, "rubber", color="#232323")
    return s3d.group("dropper_bulb", solid)
