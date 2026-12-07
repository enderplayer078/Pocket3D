import sand3d as s3d


def ladle():
    bowl_placed = s3d.at(bowl(), x=21.6, y=177.8, z=0.6)
    handle_placed = s3d.at(handle(), x=2, y=172, z=1.5)
    return s3d.assembly("ladle", bowl_placed, handle_placed)


def bowl(r=74.6, t=1.2, tilt=-94.5):
    profile = s3d.poly([(0,r), s3d.arc(center=(0,0), r=r, start=90, end=0), (r-t,0), s3d.arc(center=(0,0), r=r-t, start=0, end=90)])
    shell = s3d.revolve("bowl_shell", profile)
    shell = s3d.at(shell, rx=tilt, z=r)
    s3d.material(shell, "brushed_steel", color="#e6e6e6")
    return s3d.group("bowl_group", shell)


def handle(length=400, r=45, t=2, cx=12, start=230, end=274, slope=84, skew=3.7, hook_reach=12, hook_drop=35, hole_d=13):
    profile = s3d.poly([s3d.arc(center=(cx,r), r=r, start=start, end=end), s3d.arc(center=(cx,r), r=r-t, start=end, end=start)])
    path = s3d.spline([(0,0,0), (0,0,length-hook_reach), (0,0,length), (0,-hook_reach/3,length+hook_reach), (0,-hook_drop/2,length+hook_reach/2), (0,-hook_drop,length)], tangents=((0,0,1),(0,-1,-1)))
    strip = s3d.sweep("strip", profile, path=path)
    s3d.hole(strip, d=hole_d, on=s3d.Frame(origin=(0,r,length-50), normal=(0,-1,0)))
    strip = s3d.at(strip, rx=slope, rz=skew)
    s3d.material(strip, "brushed_steel", color="#e6e6e6")
    return s3d.group("handle_group", strip)
