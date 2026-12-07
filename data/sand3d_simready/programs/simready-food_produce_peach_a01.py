import sand3d as s3d


def peach():
    body = s3d.at(fruit_body(), z=0.1)
    return s3d.assembly('peach', body)


def fruit_body(h=75, middle=36, groove=45, cap_shift=1, pit_d=24):
    outline = [(40,10), (24,32), (3,40), (-24,33), (-40,2), (-32,-26), (-8,-44), (19,-39), (35,-13)]
    levels = [(0, 0.2), (7, 0.63), (23, 0.93), (middle, 1), (49, 0.97), (61, 0.82), (70, 0.61), (74, 0.3), (h, 0.03)]
    sections = []
    for z,k in levels:
        upper = max(0, (z-middle)/(h-middle))
        lower = max(0, (middle-z)/middle)
        points = [(x*k*(1-lower*0.03) - (groove*upper**6*k if i==8 else 0), y*k*(1+lower*0.08) + cap_shift*upper**6 - lower*2) for i,(x,y) in enumerate(outline)]
        sections.append(s3d.at(s3d.spline(points, closed=True), z=z))
    body = s3d.loft('flesh', *sections)
    pit = s3d.at(s3d.sphere('navel', d=pit_d), z=-pit_d/2)
    body = s3d.cut(body, pit)
    s3d.material(body, 'plastic', color='#e9a152')
    return s3d.group('fruit_body', body)
