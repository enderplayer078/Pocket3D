import sand3d as s3d

def dome_housing():
    root = s3d.at(base(), z=0)
    return s3d.assembly("dome_housing", root)

def base(r=78.35, h=61, hole_d=8, hole_r=64):
    solid = s3d.revolve("housing", s3d.poly([(0,0),(77,0),(r,7),(78,18),(74,47),(70.5,49),(70.5,52),(64,56),(49,h),(0,h)]))
    s3d.hole(solid, d=hole_d, depth=9, on=s3d.ring(n=3, r=hole_r, start=90, on=s3d.Frame(origin=(0,0,h))))
    s3d.material(solid, "painted_metal", color="#707477")
    cap = s3d.at(dome(), z=56)
    trim = s3d.at(collar(), z=52.5)
    return s3d.group("base", solid, cap, trim)

def dome(r=49, h=64.8):
    profile = s3d.poly([(0,0),(r,0),(r,7),s3d.spline([(r,7),(48,24),(44,37),(38,47),(29,55),(17,62),(0,h)], tangents=((0,1),(-1,0))),(0,0)])
    solid = s3d.revolve("dome", profile)
    s3d.material(solid, "plastic", color="#50565b", roughness=0.3)
    return s3d.group("dome", solid)

def collar(r=54, inner=48, h=9):
    solid = s3d.revolve("collar", s3d.poly([(inner,h),(r,6),(r,5),(inner,h-1)]))
    s3d.material(solid, "painted_metal", color="#777b7e")
    return s3d.group("collar", solid)