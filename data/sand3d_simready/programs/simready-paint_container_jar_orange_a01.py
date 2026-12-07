import sand3d as s3d


def canister():
    base = s3d.at(body(), z=0)
    return s3d.assembly('canister', base)


def body(d=93, h=74, wall=3, bottom=5, shoulder=57, neck_d=90):
    r = d / 2
    nr = neck_d / 2
    shell = s3d.revolve('body_shell', s3d.poly([(0,0),(r-2,0),(r,2),(r,h-shoulder/2),(nr,shoulder),(nr,h),(nr-wall,h),(nr-wall,bottom+2),(nr-wall-2,bottom),(0,bottom)]))
    s3d.material(shell, 'painted_metal', color='#777b72')
    cover = s3d.at(lid(), z=65)
    band = s3d.at(upper_band(), z=47)
    return s3d.group('body', shell, cover, band)


def lid(d=97, h=12, wall=2, inset_d=70, inset=0.7):
    r = d / 2
    top = s3d.revolve('lid', s3d.poly([(r-wall,0),(r,0),(r,h-wall/2),(r-wall/2,h),(inset_d/2+4,h),(inset_d/2,h-inset),(0,h-inset),(0,h-wall),(r-wall,h-wall)]))
    s3d.material(top, 'painted_metal', color='#777b72')
    return s3d.group('lid', top)


def upper_band(d=94, h=18, band_h=2, wall=1, tab_w=8, tab_d=4, tab_h=16):
    band = s3d.at(s3d.tube('band', d=d, d_in=d-2*wall, h=band_h), z=h-band_h)
    tab = s3d.loft('tab', s3d.station(z=0,w=tab_w/3,d=tab_d/2), s3d.station(z=tab_h/4,w=tab_w,d=tab_d), s3d.station(z=tab_h*0.65,w=tab_w,d=tab_d), s3d.station(z=tab_h,w=tab_w/2,d=tab_d/2))
    tabs = s3d.at(tab, on=s3d.ring(n=2,r=d/2-wall,start=25))
    s3d.material(band, 'painted_metal', color='#777b72')
    s3d.material(tabs, 'painted_metal', color='#777b72')
    return s3d.group('upper_band', band, tabs)