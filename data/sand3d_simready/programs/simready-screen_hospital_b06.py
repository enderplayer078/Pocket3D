import sand3d as s3d


def curtain_rail():
    rail_placed = s3d.at(rail(), x=476, y=-1081, z=2974)
    curtain_panel_placed = s3d.at(curtain_panel(), x=-1079, y=84, z=44.5)
    broad_curtain_panel_placed = s3d.at(broad_curtain_panel(), x=2012, y=66, z=44.5)
    suspension_stem_placed = s3d.at(suspension_stem(), x=-973, y=-2574, z=2980)
    second_suspension_stem_placed = s3d.at(second_suspension_stem(), x=1979, y=-2535, z=2980)
    return s3d.assembly("curtain_rail", rail_placed, curtain_panel_placed, broad_curtain_panel_placed, suspension_stem_placed, second_suspension_stem_placed)


def rail(w=3164, d=3178, h=36, bend=210):
    path = [(-w/2+h/2,d/2-h/2,h/2),(-w/2+h/2,-d/2+h/2,h/2),(w/2-h/2,-d/2+h/2,h/2),(w/2-h/2,d/2-h/2,h/2)]
    ob = s3d.wire("rail", path, d=h, fillet=bend)
    s3d.material(ob, "chrome", color="#a5a5a5")
    return s3d.group("rail_group", ob)


def curtain_panel(w=244, d=580, h=2967, t=15, folds=11):
    parts=[]
    for i in range(folds):
        p=s3d.extrude("fold", s3d.ellipse(w=w*0.66,d=d*2/(folds+1)), h=h-(i%3)*t)
        p=s3d.shell(p,t=t,open="top bottom")
        p=s3d.at(p,x=(i%2-0.5)*w*0.34,y=(i-(folds-1)/2)*d/(folds+1),z=(i%3)*t)
        parts.append(p)
    ob=s3d.join(parts[0],parts[1:])
    s3d.material(ob,"fabric",color="#b6b4ae")
    return s3d.group("curtain_panel_group",ob)


def broad_curtain_panel(w=230,d=690,h=2967,t=15,folds=12):
    parts=[]
    for i in range(folds):
        p=s3d.extrude("fold",s3d.ellipse(w=w*0.66,d=d*2/(folds+1)),h=h-(i%3)*t)
        p=s3d.shell(p,t=t,open="top bottom")
        p=s3d.at(p,x=(i%2-0.5)*w*0.34,y=(i-(folds-1)/2)*d/(folds+1),z=(i%3)*t)
        parts.append(p)
    ob=s3d.join(parts[0],parts[1:])
    s3d.material(ob,"fabric",color="#b6b4ae")
    return s3d.group("broad_curtain_panel_group",ob)


def suspension_stem(d=14,h=520):
    ob=s3d.cylinder("stem",d=d,h=h)
    s3d.material(ob,"steel",color="#a5a5a5")
    return s3d.group("suspension_stem_group",ob)


def second_suspension_stem(d=14,h=520):
    ob=s3d.cylinder("stem",d=d,h=h)
    s3d.material(ob,"steel",color="#a5a5a5")
    return s3d.group("second_suspension_stem_group",ob)
