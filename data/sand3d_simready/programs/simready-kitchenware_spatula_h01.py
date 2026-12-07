import sand3d as s3d


def spatula():
    base = s3d.at(blade(), y=122.9, z=0.2)
    return s3d.assembly("spatula", base)


def blade(w=73.93, d=127, t=1.8, neck_w=25, shoulder_w=60, neck_l=7, shoulder_y=-20, bend_h=11, tip_h=4):
    a = -d / 2
    b = a + neck_l
    c = shoulder_y
    e = d / 2
    metal = s3d.body("blade", plan=[(a, neck_w), (b, neck_w), (c, shoulder_w), (e-3, w), (e, w-6)], top=[(a,bend_h+t), (b,bend_h+t), (c,t), (e,tip_h+t)], bottom=[(a,bend_h), (b,bend_h), (c,0), (e,tip_h)], n=20)
    s3d.material(metal, "steel", color="#a9abad")
    grip = s3d.at(handle(), y=-154, z=4.45)
    return s3d.group("blade_group", metal, grip)


def handle(w=37, d=185, h=7, tip_w=29, corner=4, bevel=1.2, slope=2.8):
    outline = s3d.poly([(-w/2,-d/2), (w/2,-d/2), (tip_w/2,d/2), (-tip_w/2,d/2)], fillet=corner)
    grip = s3d.extrude("grip", outline, h=h)
    grip = s3d.chamfer(grip, d=bevel)
    grip = s3d.at(grip, rx=slope)
    s3d.material(grip, "plastic", color="#303033", roughness=0.6)
    return s3d.group("handle_group", grip)
