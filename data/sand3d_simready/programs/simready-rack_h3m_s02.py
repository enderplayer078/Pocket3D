import sand3d as s3d
import math


def shelving():
    frame = s3d.at(end_frame(), x=33, y=1226)
    other = s3d.at(opposite_end_frame(), x=21, y=-1543)
    lower = s3d.at(lower_platform(), x=27, y=-159, z=1100)
    upper = s3d.at(upper_platform(), x=27, y=-159, z=2496)
    return s3d.assembly('shelving', frame, other, lower, upper)


def end_frame(pitch=1017, post_w=83, post_d=73, h=3000, t=15, foot_w=180, foot_d=110, foot_t=6, rail_d=52, rail_h=33, low=214, middle=1370, shelf=2521, top=2919, brace_w=32, inset=140):
    post=s3d.shell(s3d.box('upright', w=post_w, d=post_d, h=h-foot_t), t=t, open='top bottom')
    posts=s3d.at(post, on=s3d.grid(nx=2, px=pitch), z=foot_t)
    feet=s3d.at(s3d.box('foot', w=foot_w, d=foot_d, h=foot_t), on=s3d.grid(nx=2, px=pitch))
    parts=[posts, feet]
    for z in (low, middle, shelf, top):
        parts.append(s3d.at(s3d.box('end_rail', w=pitch, d=rail_d, h=rail_h), z=z-rail_h/2))
    rise=middle-low-2*inset
    brace=s3d.box('lower_diagonal', w=brace_w, d=rail_d, h=math.sqrt(pitch*pitch+rise*rise))
    parts.append(s3d.at(brace, x=pitch/2, z=low+inset, ry=-math.degrees(math.atan2(pitch,rise))))
    rise=shelf-middle-2*inset
    brace=s3d.box('upper_diagonal', w=brace_w, d=rail_d, h=math.sqrt(pitch*pitch+rise*rise))
    parts.append(s3d.at(brace, x=-pitch/2, z=middle+inset, ry=math.degrees(math.atan2(pitch,rise))))
    group=s3d.group('end_frame', parts)
    s3d.material(group, 'steel', color='#888b8c')
    return group


def opposite_end_frame(pitch=1017, post_w=83, post_d=73, h=3000, t=15, foot_w=180, foot_d=110, foot_t=6, rail_d=52, rail_h=33, low=214, middle=1370, shelf=2521, top=2919, brace_w=32, inset=140):
    post=s3d.shell(s3d.box('upright', w=post_w, d=post_d, h=h-foot_t), t=t, open='top bottom')
    posts=s3d.at(post, on=s3d.grid(nx=2, px=pitch), z=foot_t)
    feet=s3d.at(s3d.box('foot', w=foot_w, d=foot_d, h=foot_t), on=s3d.grid(nx=2, px=pitch))
    parts=[posts, feet]
    for z in (low, middle, shelf, top):
        parts.append(s3d.at(s3d.box('end_rail', w=pitch, d=rail_d, h=rail_h), z=z-rail_h/2))
    rise=middle-low-2*inset
    brace=s3d.box('lower_diagonal', w=brace_w, d=rail_d, h=math.sqrt(pitch*pitch+rise*rise))
    parts.append(s3d.at(brace, x=pitch/2, z=low+inset, ry=-math.degrees(math.atan2(pitch,rise))))
    rise=shelf-middle-2*inset
    brace=s3d.box('upper_diagonal', w=brace_w, d=rail_d, h=math.sqrt(pitch*pitch+rise*rise))
    parts.append(s3d.at(brace, x=-pitch/2, z=middle+inset, ry=math.degrees(math.atan2(pitch,rise))))
    group=s3d.group('opposite_end_frame', parts)
    s3d.material(group, 'steel', color='#888b8c')
    return group


def lower_platform(rail_pitch=1020, rail_w=80, rail_h=90, d=2769, slat_w=1020, slat_d=45, slat_h=42, slat_pitch=239.5, slat_z=56, count=11):
    rail=s3d.at(s3d.box('edge_rail', w=rail_w, d=d, h=rail_h), x=-rail_pitch/2)
    twin=s3d.transform(s3d.copy(rail), mirror='x')
    slat=s3d.box('slat', w=slat_w, d=slat_d, h=slat_h)
    slats=s3d.at(slat, on=s3d.grid(nx=1, ny=count, py=slat_pitch), z=slat_z)
    group=s3d.group('lower_platform', rail, twin, slats)
    s3d.material(group, 'steel', color='#888b8c')
    return group


def upper_platform(rail_pitch=1020, rail_w=80, rail_h=90, d=2769, slat_w=1020, slat_d=45, slat_h=42, slat_pitch=239.5, slat_z=56, count=11):
    rail=s3d.at(s3d.box('edge_rail', w=rail_w, d=d, h=rail_h), x=-rail_pitch/2)
    twin=s3d.transform(s3d.copy(rail), mirror='x')
    slat=s3d.box('slat', w=slat_w, d=slat_d, h=slat_h)
    slats=s3d.at(slat, on=s3d.grid(nx=1, ny=count, py=slat_pitch), z=slat_z)
    group=s3d.group('upper_platform', rail, twin, slats)
    s3d.material(group, 'steel', color='#888b8c')
    return group
