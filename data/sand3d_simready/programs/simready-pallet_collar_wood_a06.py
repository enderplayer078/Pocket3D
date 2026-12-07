import sand3d as s3d


def pallet():
    central = s3d.at(central_stringer(), z=15)
    outer = s3d.at(outer_stringer(), x=387.5, z=15)
    image = s3d.transform(s3d.copy(outer), mirror="x")
    top = s3d.at(deck(), z=94)
    bottom = s3d.at(bottom_boards(), z=0)
    return s3d.assembly("pallet", central, outer, image, top, bottom)


def central_stringer(w=25, d=1200, h=80, notch_d=296, notch_h=32, pitch=590):
    beam = s3d.box("beam", w=w, d=d, h=h)
    tool = s3d.box("opening", w=w*2, d=notch_d, h=notch_h*2)
    tools = s3d.at(tool, on=s3d.grid(nx=1, ny=2, py=pitch), z=-notch_h)
    beam = s3d.cut(beam, tools)
    s3d.material(beam, kind="pine", color="#b49a70")
    return s3d.group("central_stringer", beam)


def outer_stringer(w=25, d=1200, h=80, notch_d=296, notch_h=32, pitch=590):
    beam = s3d.box("beam", w=w, d=d, h=h)
    tool = s3d.box("opening", w=w*2, d=notch_d, h=notch_h*2)
    tools = s3d.at(tool, on=s3d.grid(nx=1, ny=2, py=pitch), z=-notch_h)
    beam = s3d.cut(beam, tools)
    s3d.material(beam, kind="pine", color="#b49a70")
    return s3d.group("outer_stringer", beam)


def deck(w=800, d=1200, h=15, end_d=133, board_d=70, inner=75, pitch=140, bevel=2):
    end = s3d.box("end_board", w=w, d=end_d, h=h)
    end = s3d.chamfer(end, d=bevel)
    ends = s3d.at(end, on=s3d.grid(nx=1, ny=2, py=d-end_d))
    boards = []
    for y in (-inner-2*pitch, -inner-pitch, -inner, inner, inner+pitch, inner+2*pitch):
        board = s3d.box("deck_board", w=w, d=board_d, h=h)
        board = s3d.chamfer(board, d=bevel)
        boards.append(s3d.at(board, y=y))
    result = s3d.group("deck", ends, boards)
    s3d.material(result, kind="pine", color="#bda47b")
    return result


def bottom_boards(w=800, d=1200, h=17, end_d=133, board_d=60, pitch=110, bevel=2):
    end = s3d.box("bottom_end", w=w, d=end_d, h=h)
    end = s3d.chamfer(end, d=bevel)
    ends = s3d.at(end, on=s3d.grid(nx=1, ny=2, py=d-end_d))
    middle = s3d.box("bottom_middle", w=w, d=board_d, h=h)
    middle = s3d.chamfer(middle, d=bevel)
    middles = s3d.at(middle, on=s3d.grid(nx=1, ny=3, py=pitch))
    result = s3d.group("bottom_boards", ends, middles)
    s3d.material(result, kind="pine", color="#b49a70")
    return result