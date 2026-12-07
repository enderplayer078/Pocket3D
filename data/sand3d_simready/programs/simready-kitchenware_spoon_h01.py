import sand3d as s3d


def spoon():
    shaft = s3d.at(handle(), y=-4, z=0.3)
    cup = s3d.at(bowl(), y=38.5)
    end = s3d.at(leaf_end(), y=-42)
    return s3d.assembly('spoon', shaft, cup, end)


def handle(t=1, length=48, w=9, rise=7):
    solid = s3d.body('handle', plan=[(-length/2, w*0.85),(-17,w),(-5,7),(8,5),(18,5),(length/2,7)], top=[(-length/2,2),(-17,2.5),(-5,4),(8,6),(18,rise),(length/2,rise)], bottom=[(-length/2,2-t),(-17,2.5-t),(-5,4-t),(8,6-t),(18,rise-t),(length/2,rise-t)], n=4)
    s3d.material(solid, 'steel', color='#b5b5b5')
    return s3d.group('handle', solid)


def bowl(diameter=40, sx=0.73, sy=1.32, sz=0.9, depth=7.7, t=1):
    outer = s3d.scale(s3d.sphere('bowl', d=diameter), s=(sx,sy,sz))
    outer = s3d.split(outer, s3d.Frame(origin=(0,0,depth)), keep='below')
    outer = s3d.shell(outer, t=t, open='cut')
    outer = s3d.at(outer, rx=2)
    s3d.material(outer, 'steel', color='#e6e6e6')
    return s3d.group('bowl', outer)


def leaf_end(w=18, d=33, t=1, rise=1.7):
    solid = s3d.body('leaf', plan=[(-d/2,0.5),(-d*0.38,6),(-d*0.18,16),(0,w),(d*0.22,14),(d*0.4,8),(d/2,8)], top=[(-d/2,t), (d/2,t+rise)], bottom=[(-d/2,0),(d/2,rise)], n=4)
    s3d.material(solid, 'steel', color='#b5b5b5')
    return s3d.group('leaf_end', solid)
