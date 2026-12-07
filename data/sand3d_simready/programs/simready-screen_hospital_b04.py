import sand3d as s3d


def curtain_enclosure():
    rail = s3d.at(overhead_rail(), x=1580, z=2974)
    broad = s3d.at(broad_curtain(), x=1570, y=1546, z=45)
    corner = s3d.at(corner_curtain(), x=3126, y=810, z=45)
    gathered = s3d.at(gathered_curtain(), x=398, y=-1548, z=45)
    return s3d.assembly('curtain_enclosure', rail, broad, corner, gathered)


def overhead_rail(w=3139, d=3092, h=526, diameter=36, radius=150, rod_d=14):
    rail = s3d.wire('rail', path=[(-1580,-d/2,diameter/2),(w-1580,-d/2,diameter/2),(w-1580,d/2,diameter/2),(-1580,d/2,diameter/2)], d=diameter, fillet=radius)
    rods = s3d.at(s3d.cylinder('upright', d=rod_d, h=h), on=s3d.grid(nx=1, ny=2, py=d-rod_d*10), x=w-1580-radius/2, z=diameter/2)
    s3d.material(rail, 'chrome', color='#969998')
    s3d.material(rods, 'chrome', color='#969998')
    return s3d.group('overhead_rail', rail, rods)


def broad_curtain(w=3140, d=132, h=2915, t=16):
    path = s3d.spline([(-w/2,-12),(-632,12),(-422,-29),(-261,34),(-106,-29),(414,-17),(556,22),(701,-22),(1008,-22),(1214,31),(w/2,-40)])
    sheet = s3d.extrude('fabric', s3d.stroke(path, t=t), h=h)
    s3d.material(sheet, 'fabric', color='#858984')
    return s3d.group('broad_curtain', sheet)


def corner_curtain(w=228, d=1530, h=2915, t=15):
    path = s3d.spline([(-2,-d/2),(48,-578),(-28,-430),(6,-300),(20,-180),(-8,33),(25,172),(-46,300),(82,408),(-34,525),(2,637),(-70,d/2)])
    sheet = s3d.extrude('fabric', s3d.stroke(path, t=t), h=h)
    s3d.material(sheet, 'fabric', color='#858984')
    return s3d.group('corner_curtain', sheet)


def gathered_curtain(w=580, d=250, h=2915, t=15):
    path = s3d.spline([(-w/2,0),(-180,-d/2),(-65,d/2),(50,-d/2),(165,d/2),(w/2,0)])
    sheet = s3d.extrude('fabric', s3d.stroke(path, t=t), h=h)
    s3d.material(sheet, 'fabric', color='#858984')
    return s3d.group('gathered_curtain', sheet)
