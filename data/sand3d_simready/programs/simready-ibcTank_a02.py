import sand3d as s3d


def ibc_tank():
    base = s3d.at(pallet(), z=0)
    vessel = s3d.at(tank(), y=-3, z=90)
    frame = s3d.at(cage(), y=-1, z=112)
    return s3d.assembly('ibc_tank', base, vessel, frame)


def pallet(w=1048, d=1256, h=124, rim=35, deck=24, foot=154):
    top = s3d.at(s3d.extrude('deck', s3d.rect(w, d, r=85), h=deck), z=h-deck)
    bottom = s3d.extrude('bottom_frame', s3d.rect(w-24, d-24, r=75), h=18)
    bottom = s3d.pocket(bottom, s3d.rect(w-2*rim, d-2*rim, r=50), depth=18)
    feet = s3d.at(s3d.extrude('feet', s3d.rect(foot, foot, r=25), h=h-deck+2), on=s3d.grid(nx=2, ny=2, px=w-foot, py=d-foot))
    s3d.material(top, 'steel', color='#777d80')
    s3d.material(bottom, 'steel', color='#777d80')
    s3d.material(feet, 'plastic', color='#303438')
    return s3d.group('pallet', top, bottom, feet)


def tank(w=970, d=1180, h=1060, corner=100, shoulder=100):
    solid = s3d.extrude('vessel', s3d.rect(w, d, r=corner), h=h)
    solid = s3d.fillet(solid, r=shoulder, edges='top')
    solid = s3d.fillet(solid, r=corner/2, edges='bottom')
    s3d.material(solid, 'plastic', color='#e3e5dc')
    filler_cap_placed = s3d.at(filler_cap(), z=1062)
    outlet_placed = s3d.at(outlet(), y=-583, z=-6)
    return s3d.group('tank', solid, filler_cap_placed, outlet_placed)


def filler_cap(w=194, h=52):
    cap = s3d.cylinder('cap', d=w, h=h)
    cap = s3d.fillet(cap, r=h/10, edges='top')
    s3d.material(cap, 'plastic', color='#313737')
    return s3d.group('filler_cap', cap)


def outlet(w=125, d=125, h=138, bore=58):
    neck = s3d.at(s3d.cylinder('valve_body', d=bore, h=d*0.7), y=d/2, z=h/2, rx=90)
    end = s3d.at(s3d.cylinder('spout', d=bore*1.2, h=d/2), y=-d/6, z=h/2, rx=140)
    handle = s3d.at(s3d.box('lever', w=w*0.8, d=bore/3, h=bore/4), z=h-bore/4)
    s3d.material(neck, 'plastic', color='#e0e1d8')
    s3d.material(end, 'plastic', color='#343b3c')
    s3d.material(handle, 'plastic', color='#a32a23')
    return s3d.group('outlet', neck, end, handle)


def cage(w=1046, d=1254, h=1076, bar=24, radius=110, pitch=210):
    rails = []
    for z in (-16, 195, 405, 616, 826, h-bar):
        rail = s3d.at(s3d.wire('rail', s3d.rect(w-bar, d-bar, r=radius), d=bar), z=z)
        s3d.material(rail, 'steel', color='#91999c')
        rails.append(rail)
    uprights = []
    for y in (-459, -240, -80, 80, 240, 459):
        post = s3d.at(s3d.cylinder('upright', d=bar, h=h-bar/2), x=497, y=y)
        twin = s3d.transform(s3d.copy(post), mirror='x')
        s3d.material(post, 'steel', color='#91999c')
        s3d.material(twin, 'steel', color='#91999c')
        uprights.extend([post, twin])
    for x in (-357, -214, 214, 357):
        post = s3d.at(s3d.cylinder('end_upright', d=bar, h=h-bar/2), x=x, y=d/2-bar)
        twin = s3d.transform(s3d.copy(post), mirror='y')
        s3d.material(post, 'steel', color='#91999c')
        s3d.material(twin, 'steel', color='#91999c')
        uprights.extend([post, twin])
    side_panel_placed = s3d.at(side_panel(), y=-613, z=405)
    return s3d.group('cage', *rails, *uprights, side_panel_placed)


def side_panel(w=860, d=6, h=446):
    panel = s3d.box('label_plate', w=w, d=d, h=h)
    s3d.material(panel, 'steel', color='#777e80')
    return s3d.group('side_panel', panel)
