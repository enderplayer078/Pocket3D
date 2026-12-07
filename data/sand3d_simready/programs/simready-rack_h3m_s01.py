import sand3d as s3d
import math


def rack():
    lower = s3d.at(lower_deck(), y=-121, z=1102)
    end = s3d.at(end_frame(), x=1687, y=-121)
    image = s3d.transform(s3d.copy(end), mirror="x")
    upper = s3d.at(upper_deck(), y=-121, z=2502)
    return s3d.assembly("rack", lower, end, image, upper)


def lower_deck(w=3448, d=1112, h=90, rail_w=80, rail_h=56, bar_w=45, bar_h=42, pitch=240, count=14):
    rails = s3d.at(s3d.box("side_rail", w=w, d=rail_w, h=rail_h), on=s3d.grid(nx=1, ny=2, py=d-rail_w))
    lips = s3d.at(s3d.box("raised_edge", w=w, d=32, h=h), on=s3d.grid(nx=1, ny=2, py=d-32))
    bars = s3d.at(s3d.box("crossbar", w=bar_w, d=d-rail_w, h=bar_h), on=s3d.grid(nx=count, px=pitch), z=h-bar_h)
    ends = s3d.at(s3d.box("end_border", w=52, d=d-rail_w, h=32), on=s3d.grid(nx=2, px=w-52), z=h-32)
    body = s3d.join(rails[0], rails[1:], lips, bars, ends)
    s3d.material(body, "steel", color="#888b89")
    return s3d.group("lower_deck", body)


def end_frame(w=73, d=1018, h=3000, foot_w=110, foot_d=181, foot_h=10, tie_w=52, tie_h=33, low=214, mid=1372, high=2526, top=2924, brace_t=30, brace_span=940, brace_rise=840, brace_low=790, brace_high=1948):
    posts = s3d.at(s3d.box("upright", w=w, d=83, h=h), on=s3d.grid(nx=1, ny=2, py=d))
    feet = s3d.at(s3d.box("footplate", w=foot_w, d=foot_d, h=foot_h), on=s3d.grid(nx=1, ny=2, py=d))
    ties = []
    for level in (low, mid, high, top):
        ties.append(s3d.at(s3d.box("end_tie", w=tie_w, d=d, h=tie_h), z=level-tie_h/2))
    braces = []
    angle = math.degrees(math.atan2(brace_rise, brace_span))
    length = math.hypot(brace_span, brace_rise)
    for level, tilt in ((brace_low, angle), (brace_high, -angle)):
        braces.append(s3d.at(s3d.box("diagonal", w=tie_w, d=length, h=brace_t), z=level, rx=tilt))
    body = s3d.join(posts[0], posts[1:], feet, ties, braces)
    s3d.material(body, "steel", color="#888b89")
    return s3d.group("end_frame", body)


def upper_deck(w=3448, d=1112, h=90, rail_w=80, rail_h=56, bar_w=45, bar_h=42, pitch=240, count=14):
    rails = s3d.at(s3d.box("side_rail", w=w, d=rail_w, h=rail_h), on=s3d.grid(nx=1, ny=2, py=d-rail_w))
    lips = s3d.at(s3d.box("raised_edge", w=w, d=32, h=h), on=s3d.grid(nx=1, ny=2, py=d-32))
    bars = s3d.at(s3d.box("crossbar", w=bar_w, d=d-rail_w, h=bar_h), on=s3d.grid(nx=count, px=pitch), z=h-bar_h)
    ends = s3d.at(s3d.box("end_border", w=52, d=d-rail_w, h=32), on=s3d.grid(nx=2, px=w-52), z=h-32)
    body = s3d.join(rails[0], rails[1:], lips, bars, ends)
    s3d.material(body, "steel", color="#888b89")
    return s3d.group("upper_deck", body)
