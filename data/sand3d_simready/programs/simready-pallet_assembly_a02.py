import sand3d as s3d


def pallet_stack():
    base = s3d.at(pallet(), z=0)
    load = s3d.at(lower_course(), z=117)
    return s3d.assembly('pallet_stack', base, load)


def pallet(w=898, d=900, h=121, runner_w=108, runner_pitch=396, board_t=22, bearer_d=32, bearer_pitch=431, deck_w=110, deck_pitch=197):
    runners = s3d.at(s3d.box('runners', w=runner_w, d=d, h=board_t), on=s3d.grid(nx=3, px=runner_pitch))
    bearers = s3d.at(s3d.box('bearers', w=w, d=bearer_d, h=h-2*board_t+2), on=s3d.grid(nx=1, ny=3, py=bearer_pitch), z=board_t-1)
    deck = s3d.at(s3d.box('deck', w=deck_w, d=d, h=board_t), on=s3d.grid(nx=5, px=deck_pitch), z=h-board_t)
    solid = runners[0]
    s3d.join(solid, runners[1:], bearers, deck)
    s3d.material(solid, kind='pine', color='#9c805b')
    return s3d.group('pallet', solid)


def lower_course(w=838, d=876, h=167, gap=3, lip=5, overlap=15):
    solid = s3d.box('lower_blocks', w=w, d=d, h=h)
    seam = s3d.at(s3d.box('joint', w=gap, d=d+gap, h=h), x=w/6)
    s3d.cut(solid, seam)
    core = s3d.at(s3d.box('core', w=w-gap*2, d=d-gap*2, h=h-gap), z=gap/2)
    ledge = s3d.at(s3d.box('lower_lip', w=w+lip, d=d, h=lip), z=h-lip)
    s3d.join(solid, core, ledge)
    s3d.material(solid, kind='concrete', color='#99958d')
    carried = s3d.at(middle_course(h=111), z=h-overlap)
    return s3d.group('lower_course', solid, carried)


def middle_course(w=830, d=832, h=98, gap=3, lip=4):
    solid = s3d.box('middle_blocks', w=w, d=d, h=h)
    joint = s3d.at(s3d.box('joint', w=gap, d=d+gap, h=h), x=-w/6)
    s3d.cut(solid, joint)
    core = s3d.at(s3d.box('core', w=w-gap*2, d=d-gap*2, h=h-gap), z=gap/2)
    ledge = s3d.at(s3d.box('middle_lip', w=w+lip, d=d+lip, h=lip), z=h-lip)
    s3d.join(solid, core, ledge)
    s3d.material(solid, kind='concrete', color='#99958d')
    carried = s3d.at(top_course(), z=h-lip)
    return s3d.group('middle_course', solid, carried)


def top_course(w=828, d=824, h=125, gap=3, strip=156, step=6):
    broad = s3d.at(s3d.box('broad_top_blocks', w=w-3*strip-gap, d=(d-gap)/2, h=h-step), x=-(3*strip+gap)/2, on=s3d.grid(nx=1, ny=2, py=(d+gap)/2))
    narrow = s3d.at(s3d.box('narrow_top_blocks', w=strip-gap, d=(d-gap)/2, h=h), on=s3d.grid(nx=3, ny=2, px=strip, py=(d+gap)/2), x=(w-3*strip)/2)
    core = s3d.box('block_core', w=w-gap*2, d=d-gap*2, h=h-step-gap)
    s3d.join(core, broad, narrow)
    s3d.material(core, kind='concrete', color='#99958d')
    return s3d.group('top_course', core)
