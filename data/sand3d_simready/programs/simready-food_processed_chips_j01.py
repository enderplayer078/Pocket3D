import sand3d as s3d


def pillow():
    pad = s3d.at(cushion(), x=2.527, z=0.09)
    return s3d.assembly('pillow', pad)


def cushion(w=126, d=150, h=45):
    sections = [(0,113,h), (38,117,39), (51,122,33), (62,w,24), (68,w,14), (72,w,5), (d/2,w,1)]
    levels = [s3d.station(z=-y, w=a, d=b, n=2.2) for y,a,b in reversed(sections[1:])]
    levels += [s3d.station(z=y, w=a, d=b, n=2.2) for y,a,b in sections]
    pad = s3d.at(s3d.loft('padding', *levels), rx=90, z=h/2)
    s3d.material(pad, 'fabric', color='#e6e6e6')
    border = s3d.at(flat_border(), z=h/2-0.6)
    return s3d.group('cushion', pad, border)


def flat_border(w=126.9, d=159.4, h=1.2, inset=9, shoulder=55, corner=6):
    outline = s3d.poly([(-w/2+corner,-d/2), (w/2-corner,-d/2), (w/2,-d/2+corner), (w/2,-shoulder), (w/2-inset,0), (w/2,shoulder), (w/2,d/2-corner), (w/2-corner,d/2), (-w/2+corner,d/2), (-w/2,d/2-corner), (-w/2,shoulder), (-w/2+inset,0), (-w/2,-shoulder), (-w/2,-d/2+corner)])
    flange = s3d.extrude('sewn_flange', outline, h=h)
    s3d.material(flange, 'fabric', color='#e6e6e6')
    return s3d.group('flat_border', flange)
