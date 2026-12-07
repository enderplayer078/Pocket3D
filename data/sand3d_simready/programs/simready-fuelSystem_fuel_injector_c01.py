import sand3d as s3d


def plunger():
    barrel = s3d.at(middle_barrel(), x=2.5, y=7, z=0.78)
    shaft = s3d.at(projecting_shaft(), x=-15.64, y=7, z=3.03)
    stem = s3d.at(spring_stem(), x=17.64, y=7, z=2.28)
    housing = s3d.at(offset_housing(), x=7, y=-4.1, z=0.075)
    return s3d.assembly('plunger', barrel, shaft, stem, housing)


def middle_barrel(w=17,d=12,h=12,neck=6.7,scoop_d=2.8):
    profile=[(0,-w/2),(neck/2,-w/2),(neck/2,-5.8),(5,-5.8),(5,-3),(5.5,-2.7),(5.5,-2),(5.1,-1.8),(5.1,1.5),(5.8,2.8),(6,4),(6,6.7),(5.1,7),(5.1,w/2),(0,w/2)]
    solid=s3d.at(s3d.revolve('barrel',s3d.poly(profile)),ry=90,z=h/2)
    scoop=s3d.at(s3d.cylinder('scoop',d=scoop_d,h=d*2),rx=90,x=4.5,y=d,z=h)
    underside=s3d.at(s3d.copy(scoop),z=0)
    solid=s3d.cut(solid,scoop,underside)
    s3d.material(solid,'steel',color='#888b8d')
    return s3d.group('middle_barrel',solid)


def projecting_shaft(w=19.28,d=7.5,h=7.5,pin=1.9,shank=5.1,flat=2.5,flat_l=2.8):
    solid=s3d.at(s3d.revolve('shaft',s3d.poly([(0,-w/2),(pin/2,-w/2),(pin/2,-5.5),(2.3,-5.5),(shank/2,-5.1),(shank/2,2.5),(3.35,5.4),(3.35,w/2),(0,w/2)])),ry=90,z=h/2)
    tool=s3d.at(s3d.box('flat_cut',w=flat_l,d=d,h=h*2),x=4,y=flat+d/2,z=-h/2)
    twin=s3d.at(s3d.copy(tool),y=-flat-d/2)
    solid=s3d.cut(solid,tool,twin)
    s3d.material(solid,'brushed_steel',color='#96999b')
    return s3d.group('projecting_shaft',solid)


def spring_stem(w=15.28, d=9, h=9, stem_d=6.7, plate=0.65, tip=4.1):
    profile=[(0,-w/2),(stem_d/2,-w/2),(stem_d/2,-0.3),(tip/2,1.3),(tip/2,6),(d/2,6),(d/2,6+plate),(tip/2,6+plate),(tip/2,w/2),(0,w/2)]
    solid=s3d.at(s3d.revolve('stem',s3d.poly(profile)),ry=90,z=h/2)
    s3d.material(solid,'steel',color='#888b8d')
    compression_coil_placed=s3d.at(compression_coil(),x=-0.5,z=-0.25)
    return s3d.group('spring_stem',solid,compression_coil_placed)


def compression_coil(w=13.8,d=9.5,h=9.5,wire=0.65,turns=5.5):
    coil = s3d.wire('spring',s3d.helix(d=d-wire,pitch=(w-wire)/turns,h=w-wire),d=wire)
    coil = s3d.at(coil,ry=90,x=-(w-wire)/2,z=h/2)
    s3d.material(coil,'steel',color='#777b7e')
    return s3d.group('compression_coil',coil)


def offset_housing(w=13.41,d=11.6,h=13.41, rim=0.3):
    profile=[(0,-4.5),(4.2,-4.5),s3d.spline([(4.2,-4.5),(5.3,-3.3),(6.2,-1.5),(6.5,0),(6.5,2.4)]),(w/2,2.4),(w/2,2.8),(6.25,3.1),(5.2,4),(3.2,4.8),(0,5.3)]
    solid=s3d.at(s3d.revolve('housing',s3d.poly(profile)),rx=-90,z=h/2)
    s3d.material(solid,'steel',color='#85898b')
    terminal_tab_placed=s3d.at(terminal_tab(),x=0.8,y=-6.3,z=4.455)
    return s3d.group('offset_housing',solid,terminal_tab_placed)


def terminal_tab(w=7,d=5.01,h=4.5):
    tab = s3d.at(s3d.box('tab',w=w,d=d,h=h*0.6),z=h*0.2)
    knob = s3d.at(s3d.sphere('projection',d=h*1.6),y=d/3,z=-h*0.3)
    solid=s3d.join(tab,knob)
    s3d.material(solid,'steel',color='#96999b')
    return s3d.group('terminal_tab',solid)
