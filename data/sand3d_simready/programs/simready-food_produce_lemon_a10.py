import sand3d as s3d


def lemon():
    fruit = s3d.at(fruit_body(), x=0, y=0, z=0.6)
    return s3d.assembly("lemon", fruit)


def fruit_body(h=71.7, sag=4, offset=2):
    sections = [s3d.station(z=y, w=w, d=d, x=offset*(y/50)**4, y=sag*(y/50)**4) for y,w,d in [(-50.8,0.1,0.1),(-47,17,16),(-35,52,49),(-21,69,65),(-6,75.5,71.5),(8,75,71),(22,68,65),(37,47,46),(44,24,28),(51,8,9),(52.4,0.1,0.1)]]
    body = s3d.loft("lemon_skin", *sections)
    body = s3d.at(body, rx=-90, z=h/2)
    s3d.material(body, "plastic", color="#e9bd23")
    return s3d.group("fruit_body", body)
