import sand3d as s3d


def cushion():
    seat = s3d.at(cushioned_seat(), x=-1.7, y=2.2, z=0.2)
    return s3d.assembly('cushion', seat)


def cushioned_seat(w=219.6, d=221, h=50.7, foot=20, shoulder=194, crown_w=65, crown_d=50, back=60, hollow=13, shift=10, egg=0.12, belly_depth=180):
    outer = s3d.loft('cushion',
        s3d.station(z=2, w=foot*2, d=100, y=crown_d/2),
        s3d.station(z=shift/2, w=120, d=belly_depth),
        s3d.station(z=8, w=w-foot, d=d-foot, taper=egg),
        s3d.station(z=hollow, w=w-4, d=d-4, taper=egg),
        s3d.station(z=shift*2, w=w, d=d, taper=egg),
        s3d.station(z=29, w=w-6, d=d-1, taper=egg),
        s3d.station(z=40, w=shoulder, d=belly_depth, y=shift, x=shift/2, taper=egg),
        s3d.station(z=47, w=160, d=113, y=35, x=shift/2),
        s3d.station(z=h, w=crown_w, d=crown_d, y=back, x=-35/2))
    depression = s3d.loft('depression',
        s3d.station(z=hollow, w=25, d=25, y=shift),
        s3d.station(z=18, w=crown_w, d=back),
        s3d.station(z=27, w=80, d=100, x=shift/2, y=-(foot+shift)/4),
        s3d.station(z=40, w=135, d=160, x=shift, y=-35/2),
        s3d.station(z=h+shift, w=200, d=200, x=shift))
    outer = s3d.cut(outer, depression)
    gathering = s3d.at(s3d.dome('gathered_floor', d=crown_d, h=shift/2), x=-shift, y=-shift/2, z=hollow-1)
    outer = s3d.join(outer, gathering)
    s3d.material(outer, 'fabric', color='#b8aea0')
    return s3d.group('cushioned_seat', outer)
