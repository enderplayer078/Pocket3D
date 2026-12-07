import sand3d as s3d


def strawberry():
    fruit_placed = s3d.at(fruit(), x=2.9, y=-4, z=0.1)
    leafy_crown_placed = s3d.at(leafy_crown(), x=3, y=8.6, z=5.3)
    return s3d.assembly("strawberry", fruit_placed, leafy_crown_placed)


def fruit(w=23.4, h=22, shoulder=11, section_n=1.95):
    ob = s3d.loft("fruit", s3d.station(z=0, w=1, d=1, y=4), s3d.station(z=1, w=6, d=6, y=4, n=section_n), s3d.station(z=3, w=11, d=11, y=3, n=section_n), s3d.station(z=8, w=18, d=17, y=1, n=section_n), s3d.station(z=13, w=22, d=21, n=section_n), s3d.station(z=18, w=w, d=h, n=section_n), s3d.station(z=20, w=23.5, d=21.5, y=-0.4, x=0.3, n=section_n), s3d.station(z=23, w=21, d=18, n=section_n), s3d.station(z=25, w=16, d=14, n=section_n), s3d.station(z=26, w=6, d=8), s3d.station(z=26.5, w=1, d=1))
    ob = s3d.at(ob, rx=-90, y=-14, z=shoulder)
    s3d.material(ob, "plastic", color="#c52b32", roughness=0.48)
    return s3d.group("fruit_group", ob)


def leafy_crown(w=19, h=18.8, blade_w=4.4, thickness=1, length=10, tilt=102):
    tiers = []
    for tier in range(3):
        reach = length-tier*0.4
        if tier == 0:
            reach = length*0.62
        leaf = crown_blade(w=blade_w, t=thickness, length=reach)
        leaf = s3d.at(leaf, rx=-90)
        blades = s3d.at(leaf, on=s3d.ring(n=5, r=0, start=tier*24))
        layer = s3d.group("tier", blades)
        layer = s3d.transform(layer, rx=tilt, z=h/2, y=-thickness+(tier==0)*thickness)
        tiers.append(layer)
    return s3d.group("leafy_crown_group", tiers)


def crown_blade(w, t, length):
    ob = s3d.loft("blade", s3d.station(z=0, w=w/2, d=t, n=1), s3d.station(z=length/3, w=w, d=t, y=t/2, n=1), s3d.station(z=length*0.7, w=w*0.65, d=t, y=t/2, n=1), s3d.station(z=length, w=t/10, d=t/10, y=t, n=1))
    s3d.material(ob, "plastic", color="#39712c", roughness=0.6)
    return ob
