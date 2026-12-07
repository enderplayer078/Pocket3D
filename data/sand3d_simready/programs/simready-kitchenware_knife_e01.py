import sand3d as s3d


def knife():
    grip = s3d.at(handle(), x=0, y=-20, z=0)
    steel = s3d.at(blade(), x=0, y=-22, z=3.2)
    return s3d.assembly("knife", grip, steel)


def handle(w=23.65, d=111, h=7.365):
    sections = []
    for length, width, center, thick in [(0,w,1.2,h*0.8),(4,18,-1,h),(10,13,-4,h),(25,13,-3.5,h),(55,15,-1.5,h),(80,14,-1,h),(103,16,0,h),(109,12,-1,h*0.9),(d,4,-1,h*0.4)]:
        sections.append(s3d.station(z=length,w=width,d=thick,x=center,n=2.4))
    grip = s3d.loft("rounded_grip", *sections)
    grip = s3d.at(grip, rx=90, z=h/2)
    s3d.material(grip, "brushed_steel", color="#929493")
    return s3d.group("handle", grip)


def blade(w=22, d=141, h=1.4):
    sections = []
    for length, width, center, thick in [(0,w,1,h),(62,20,0,h),(97,17,-0.5,h),(112,13,-1,h),(130,5,-2.5,h*0.6),(d,0.1,-5,h*0.1)]:
        sections.append(s3d.station(z=length,w=width,d=thick,x=center,n=2))
    steel = s3d.loft("blade", *sections)
    steel = s3d.at(steel, rx=-90, z=h/2)
    s3d.material(steel, "steel", color="#b5b7b8")
    return s3d.group("blade", steel)
