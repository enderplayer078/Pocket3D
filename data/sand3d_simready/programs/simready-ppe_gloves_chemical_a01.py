import sand3d as s3d


def hands():
    a = s3d.at(hand_forearm(), x=-158, y=-14, z=0.2)
    b = s3d.at(companion_hand(), x=158, y=-2)
    return s3d.assembly('hands', a, b)


def hand_forearm(w=140, fore=208, wrist=108, palm=102, thick=30, finger=24):
    ob = hand_shape(w=w, fore=fore, wrist=wrist, palm=palm, thick=thick, finger=finger, bend=0, endshift=-8, wristshift=6)
    ob = hand_digits(ob, fore=fore, palm=palm, thick=thick, finger=finger, bend=0, length=6)
    return s3d.group('hand_forearm', ob)


def hand_shape(w, fore, wrist, palm, thick, finger, bend, endshift, wristshift=0):
    sections = [(-palm, palm-finger/2, thick, bend, 3), (-palm/2, palm+finger/2, thick, bend, 3), (0, wrist, thick, wristshift, 4), (fore/3, w-finger/2, thick-finger/3, 0, 4), (fore, w, thick-finger/2, endshift, 4)]
    ob = s3d.loft('palm_forearm', *[s3d.station(z=-y, w=width, d=h, x=x, y=h/2, n=n) for y,width,h,x,n in reversed(sections)])
    ob = s3d.at(ob, rx=90)
    inner = [(-palm*1.2, finger/2, thick, bend), (-palm, palm-finger, thick/2, bend), (-palm/2, palm-finger/2, thick/3, bend), (0, wrist-finger, finger/4, wristshift), (fore/3, w-finger, finger/12, 0), (fore+finger, w-finger/2, finger/12, endshift)]
    groove = s3d.loft('hollow', *[s3d.station(z=-y, w=width, d=fore/3-low, x=x, y=(fore/3+low)/2, n=2) for y,width,low,x in reversed(inner)])
    groove = s3d.at(groove, rx=90)
    return s3d.cut(ob, groove)


def companion_hand(w=140, fore=208, wrist=108, palm=102, thick=30, finger=24):
    ob = hand_shape(w=w, fore=fore, wrist=wrist, palm=palm, thick=thick, finger=finger, bend=-16, endshift=0)
    ob = hand_digits(ob, fore=fore, palm=palm, thick=thick, finger=finger, bend=-20, length=12)
    ob = s3d.transform(ob, mirror='x')
    return s3d.group('companion_hand', ob)


def hand_digits(ob, fore, palm, thick, finger, bend, length):
    digits = [(-palm/2, -palm*0.75, -palm/2, -fore*0.75, finger*0.88), (-finger, -palm*0.75, -finger, -fore*0.88-length/3, finger), (finger/4, -palm*0.75, finger/3, -fore*0.93-length/3, finger), (palm/3, -palm*0.75, palm/2, -fore*0.82-length, finger)]
    for x0,y0,x1,y1,d in digits:
        digit = s3d.wire('finger', path=s3d.spline([(x0+bend,y0,thick/2), ((x0+x1)/2+bend,(y0+y1)/2,thick/2), (x1+bend,y1,d/2)]), d=d)
        tip = s3d.at(s3d.sphere('tip', d=d), x=x1+bend, y=y1, z=finger/120)
        root = s3d.at(s3d.sphere('knuckle', d=d), x=x0+bend, y=y0, z=(thick-d)/2)
        ob = s3d.join(ob, digit, tip, root)
    thumb = s3d.wire('thumb', path=s3d.spline([(palm/3+bend,-palm/4,thick/2), (palm*0.6+bend,-palm*0.6,finger/2), (palm*0.82+bend,-palm*1.02,finger/2)]), d=finger*0.88)
    tip = s3d.at(s3d.sphere('thumb_tip', d=finger*0.88), x=palm*0.82+bend, y=-palm*1.02, z=finger/120)
    root = s3d.at(s3d.sphere('thumb_web', d=finger*0.88), x=palm/3+bend, y=-palm/4, z=(thick-finger*0.88)/2)
    ob = s3d.join(ob, thumb, tip, root)
    s3d.material(ob, 'rubber', color='#e6e6e6')
    return ob
