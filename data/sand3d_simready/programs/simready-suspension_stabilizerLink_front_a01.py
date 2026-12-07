import sand3d as s3d


def spindle():
    stem = s3d.at(shaft(), z=86)
    lower = s3d.at(lower_drum_group(), z=17)
    upper = s3d.at(upper_drum_group(), z=163)
    return s3d.assembly("spindle", stem, lower, upper)


def shaft(d=10, h=78, collar_d=13, collar_h=10):
    core = s3d.cylinder("shaft", d=d, h=h)
    collar = s3d.at(s3d.cylinder("collar", d=collar_d, h=collar_h), z=h-collar_h)
    foot = s3d.cylinder("foot", d=collar_d, h=3)
    s3d.join(core, collar, foot)
    s3d.material(core, "steel", color="#888b8e")
    return s3d.group("shaft", core)


def lower_drum_group(h=70):
    outer = drum_profile()
    inner = s3d.at(drum_profile(), z=h, rx=180)
    s3d.join(outer, inner)
    s3d.material(outer, "steel", color="#999b9d")
    tip = s3d.at(lower_tip(), z=-17)
    return s3d.group("lower_drum_group", outer, tip)


def drum_profile(r=16.7, h=35, neck=5.5):
    return s3d.revolve("drum", s3d.poly([(0,0),(6.5,0),(15,9),(15,11),(13.5,12),(r,17),(r,26),(12.5,31),(9,31),(8,34),(neck,h),(0,h)]))


def lower_tip(d=10, h=19, collar_d=13):
    tip = s3d.cylinder("terminal", d=d, h=h)
    collar = s3d.at(s3d.cylinder("terminal_collar", d=collar_d, h=5), z=h-5)
    step = s3d.at(s3d.cylinder("end_step", d=9, h=2), z=4)
    s3d.join(tip, collar, step)
    s3d.material(tip, "steel", color="#828588")
    return s3d.group("lower_tip", tip)


def upper_drum_group(h=70):
    outer = drum_profile()
    inner = s3d.at(drum_profile(), z=h, rx=180)
    s3d.join(outer, inner)
    s3d.material(outer, "steel", color="#999b9d")
    tip = s3d.at(upper_tip(), z=67.9)
    return s3d.group("upper_drum_group", outer, tip)


def upper_tip(d=10, h=19, collar_d=13):
    tip = s3d.cylinder("terminal", d=d, h=h)
    collar = s3d.cylinder("terminal_collar", d=collar_d, h=5)
    s3d.join(tip, collar)
    s3d.material(tip, "steel", color="#828588")
    return s3d.group("upper_tip", tip)
