import sand3d as s3d


def curtain_rail():
    rail = s3d.at(overhead_rail(), x=464, y=-1024, z=2974)
    straight = s3d.at(straight_curtain(), x=1968, y=150, z=38)
    gathered = s3d.at(gathered_curtain(), x=-1136, y=36, z=45)
    return s3d.assembly("curtain_rail", rail, straight, gathered)


def overhead_rail(w=3094, d=3150, h=526, rod=36, radius=250, turn=1.75):
    rail = s3d.wire("rail", path=[(-w/2,d/2,rod/2),(-w/2,-d/2,rod/2),(w/2,-d/2,rod/2),(w/2,d/2,rod/2)], d=rod, fillet=radius)
    rods = s3d.at(s3d.cylinder("suspension", d=14, h=h), on=s3d.grid(nx=2, px=w-radius/2), y=-d/2+radius/3)
    group = s3d.group("overhead_rail", rail, rods)
    s3d.material(group, kind="chrome", color="#a4a5a3")
    return s3d.transform(group, rz=turn)


def straight_curtain(w=210, d=700, h=2910, t=15, folds=10, hem=12, loop_d=80, loop_wire=8):
    lobes=[]
    for i in range(folds):
        y=(i-(folds-1)/2)*d/folds
        x=(-1)**i*w/5
        fold=s3d.loft("fold", s3d.station(z=(i%3)*hem,w=w*0.7,d=d/folds*1.5,x=x,y=y),s3d.station(z=h,w=w*0.65,d=d/folds*1.5,x=x,y=y*0.94))
        fold=s3d.shell(fold,t=t,open="start end")
        lobes.append(fold)
    loops=s3d.at(s3d.torus("hanging_loop",d=loop_d,d_wire=loop_wire),on=s3d.grid(nx=1,ny=folds//2,py=d/folds*2),rx=90,z=h+loop_d/2-t)
    cloth=s3d.group("straight_curtain",lobes,loops)
    s3d.material(cloth,kind="fabric",color="#dedbd2")
    return cloth


def gathered_curtain(w=210, d=850, h=2900, t=15, folds=10, waist=1500, hem=12, loop_d=80, loop_wire=8, band_h=42):
    lobes=[]
    for i in range(folds):
        y=(i-(folds-1)/2)*d/folds
        x=(-1)**i*w/5
        fold=s3d.loft("fold",s3d.station(z=(i%3)*hem,w=w*0.7,d=d/folds,x=x,y=y*0.61+110),s3d.station(z=waist,w=w*0.55,d=d/folds*0.85,x=x,y=y*0.52+130),s3d.station(z=h,w=w*0.65,d=d/folds*1.2,x=x+15,y=y-40))
        fold=s3d.shell(fold,t=t,open="start end")
        lobes.append(fold)
    loops=s3d.at(s3d.torus("hanging_loop",d=loop_d,d_wire=loop_wire),on=s3d.grid(nx=1,ny=folds//2,py=d/folds*2),rx=90,y=-40,z=h+loop_d/2-t)
    band=s3d.extrude("tie_band",s3d.ellipse(w=w,d=d*0.57),h=band_h)
    inner=s3d.at(s3d.extrude("band_inside",s3d.ellipse(w=w-t*2,d=d*0.57-t*2),h=band_h+t*2),z=-t)
    band=s3d.at(s3d.cut(band,inner),y=130,z=waist-band_h/2)
    cloth=s3d.group("gathered_curtain",lobes,loops,band)
    s3d.material(cloth,kind="fabric",color="#dedbd2")
    return cloth
