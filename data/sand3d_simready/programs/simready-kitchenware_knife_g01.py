import sand3d as s3d


def knife():
    grip = s3d.at(handle(), x=-3, y=-33.5, z=0.37)
    steel = s3d.at(blade(), x=-6.72, y=105.27, z=6.37)
    return s3d.assembly("knife", grip, steel)


def handle(w=32, d=123.5, h=15, r=2):
    outline = s3d.poly([(-10, d/2), (16, d/2), s3d.spline([(16,d/2),(14,45),(14,-15),(12,-50),(9,-58),(3,-61.75),(-4,-60),(-12,-53),(-16,-46),(-10,-33),(-8,-5),(-3,43)]), s3d.spline([(-3,43),(-3,50),(-10,54),(-10,d/2)])])
    grip = s3d.extrude("grip", outline, h=h)
    grip = s3d.fillet(grip, r=r, edges="top bottom")
    s3d.material(grip, "plastic", color="#292521", roughness=0.38)
    return s3d.group("handle", grip)


def blade(w=39.91, d=160, h=3, ridge=-1.3):
    outline = s3d.poly([(17.72,-d/2),(17.72,5),s3d.spline([(17.72,5),(15,40),(10,65),(7.5,d/2),(-2,60),(-10,30),(-17,0),(-w/2,-65)]),s3d.spline([(-w/2,-65),(-12,-68),(-4,-73),(-4,-d/2)])])
    steel = s3d.extrude("blade", outline, h=h)
    wedge_profile = s3d.poly([(-w/2,h/2),(ridge,h),(w,h),(w,0),(ridge,0)])
    wedge = s3d.extrude("bevel", wedge_profile, h=d, both=True)
    wedge = s3d.at(wedge, rx=90)
    steel = s3d.intersect(steel, wedge)
    s3d.material(steel, "steel", color="#aeb4b8", roughness=0.25)
    return s3d.group("blade", steel)
