import sand3d as s3d


def doughnut():
    base = s3d.at(dough_ring(), y=0.1, z=0.2)
    return s3d.assembly("doughnut", base)


def dough_ring(outer=48.3, inner=18.5, crown=34, h=31, depth_scale=0.975):
    profile = s3d.spline([(crown,0),(outer-6,3),(outer,11),(outer-1.5,23),(outer-5,h-4),(crown,h),(inner+5,h-4),(inner+1,24),(inner,10),(inner+5,3)], closed=True)
    dough = s3d.revolve("dough", profile)
    dough = s3d.scale(dough, s=(1,depth_scale,1))
    s3d.material(dough, "plastic", color="#c98a43", roughness=0.85)
    coat = s3d.at(icing(), x=0.4, z=0, ry=-0.7)
    return s3d.group("dough_ring", dough, coat)


def icing(outer=49.2, inner=18, crown=34, h=35, edge=17, depth_scale=0.965, dip_r=30, dip_depth=4, dip_x=-27, dip_y=13, scallops=11, scallop_d=30):
    profile = s3d.poly([(outer-1,edge),s3d.spline([(outer-1,edge),(outer,25),(outer-5,h-4),(outer-10,h),(crown,h),(inner+8,h-1),(inner+3,h-6),(inner,25),(inner,edge)])])
    coat = s3d.revolve("icing", profile)
    tool = s3d.sphere("scallop", d=scallop_d)
    tools = s3d.at(tool, on=s3d.ring(n=scallops, r=outer, start=8), z=edge-scallop_d+6)
    broad = s3d.at(s3d.sphere("broad_scallop", d=scallop_d+4), on=s3d.ring(n=1,r=outer,start=70), z=edge-scallop_d+2)
    coat = s3d.cut(coat, tools, broad)
    coat = s3d.scale(coat, s=(1,depth_scale,1))
    coat = s3d.dent(coat, points=[(dip_x,dip_y,h)], r=dip_r, depth=dip_depth)
    s3d.material(coat,"plastic",color="#683422",roughness=0.32)
    return s3d.group("icing",coat)
