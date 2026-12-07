import sand3d as s3d


def pear():
    fruit = s3d.at(fruit_body(), x=0, y=0, z=0)
    return s3d.assembly("pear", fruit)


def fruit_body(ratio=1.04, hollow_d=18):
    def section(y, w, center):
        return s3d.station(z=-y, w=w, d=w*ratio, y=center)
    fruit = s3d.loft("fruit", section(-45, 9, 25), section(-42, 20, 26), section(-34, 29, 27), section(-27, 38, 31), section(-19, 49, 34), section(-4, 65, 35), section(5, 66.7, 35), section(18, 60, 35), section(29, 47, 36), section(38, 31, 34), section(42, 1, 30))
    fruit = s3d.at(fruit, rx=90)
    hollow = s3d.at(s3d.sphere("hollow", d=hollow_d), y=46, z=46-hollow_d/2)
    fruit = s3d.cut(fruit, hollow)
    s3d.material(fruit, "plastic", color="#b4b340", roughness=0.65)
    stalk = s3d.at(stem(), x=0, y=-56.5, z=1)
    return s3d.group("fruit_body", fruit, stalk)


def stem(d=6):
    def section(y, w, center, x=0):
        return s3d.station(z=-y, w=w, d=w, x=x, y=center)
    stalk = s3d.loft("stalk", section(-16.5, 3, 4, -2), section(-14, 7, 4, -2), section(-8, d, 7), section(0, d, 13, 1.5), section(9, d, 19, 2), section(14, d, 24, 1))
    stalk = s3d.at(stalk, rx=90)
    s3d.material(stalk, "walnut", color="#6c492b", roughness=0.8)
    return s3d.group("stem", stalk)