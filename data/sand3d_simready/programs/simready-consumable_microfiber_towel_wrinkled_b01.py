import sand3d as s3d


def draped_sheet():
    p=s3d.at(folded_sheet(), z=0.2)
    return s3d.assembly('draped_sheet', p)


def folded_sheet(d=337.5, t=2):
    sections=[]
    crest=[(-90,8),(-55,21),(-40,7),(8,7),(20,28),(35,9),(65,7),(86,34),(108,12)]
    for y,left,right,scale,shift in [(-135,-65,157,0.45,-55),(-95,-130,157,0.75,-55),(0,-157,157-t,1,0),(90,-78,130,1,10),(180,-125,105,0.8,15)]:
        top=[(left,5)]
        for x,z in crest:
            px=x*scale+shift
            if left+t < px < right-t:
                pz=t+(z-t)*(1-max(y,0)/d)
                top.append((px,pz))
        top.append((right,5))
        profile=s3d.poly(top+[(right,t),(left,t)],fillet=t/2)
        sections.append(s3d.at(profile, y=y, rx=90))
    a=s3d.loft('sheet', *sections)
    s3d.material(a, 'fabric', color='#e6e6e6')
    return s3d.group('folded_sheet', a)
