import sand3d as s3d


def wheel():
    rim = s3d.at(rim_barrel(), x=29.9, y=0, z=0.85)
    face = s3d.at(spoke_face(), x=29.9, y=0, z=15.2)
    return s3d.assembly("wheel", rim, face)


def rim_barrel(radius=260.85, rear=-181, front=120, wall=8):
    profile = s3d.poly([(radius-7,rear),(radius-2,rear+3),(radius-2,rear+12),(radius-12,rear+17),(radius-12,rear+42),(radius-19,rear+44),(radius-23,28),(radius-32,55),(radius-32,73),(radius-18,89),(radius-18,front-13),(radius,front-13),(radius,front-2),(radius-wall,front),(radius-45,81),(radius-41,73),(radius-27,rear)])
    barrel = s3d.revolve("barrel", profile)
    barrel = s3d.at(barrel, rx=-90, z=radius)
    s3d.material(barrel, "aluminium", color="#858585")
    return s3d.group("rim_barrel", barrel)


def spoke_face(radius=246.5, back=81, depth=41, hub_r=77, hub_back=33):
    face = s3d.revolve("spoke_web", s3d.poly([(0,back),(radius-15,back),(radius+8,back+depth),(hub_r+38,back+depth),(hub_r,back+depth/2),(0,back+depth/2)]))
    long_tool = opening_long(length=depth+4)
    long_tools = s3d.at(long_tool, on=s3d.ring(n=7, r=0, start=180), z=back-2)
    short_tool = opening_triangle(length=depth+4)
    short_tools = s3d.at(short_tool, on=s3d.ring(n=7, r=0, start=180), z=back-2)
    face = s3d.cut(face, long_tools, short_tools)
    hub = s3d.at(s3d.cylinder("hub", d=hub_r*2, h=back-hub_back+depth-8), z=hub_back)
    border = s3d.at(s3d.tube("hub_border", d=116, d_in=103, h=8), z=back+depth-10)
    face = s3d.join(face, hub, border)
    face = s3d.at(face, rx=-90, z=radius)
    s3d.material(face, "aluminium", color="#c4c4c4")
    return s3d.group("spoke_face", face)


def opening_long(length=45, inner=89, outer=226, half=30):
    outline = s3d.poly([(-half,outer), (half,outer), (half+2,122), (16,inner+5), (0,inner), (-16,inner+5), (-half-2,122)], fillet=12)
    return s3d.extrude("long_opening", s3d.offset(outline, t=-4), h=length, taper=-10)


def opening_triangle(length=45):
    outline = s3d.poly([s3d.arc(center=(0,0), r=228, start=77.8, end=53), (66,130)], fillet=9)
    return s3d.extrude("triangle_opening", s3d.offset(outline, t=-4), h=length, taper=-10)
