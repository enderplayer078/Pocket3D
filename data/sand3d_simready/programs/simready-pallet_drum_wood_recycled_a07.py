import sand3d as s3d


def slatted_platform():
    middle = s3d.at(middle_support(), z=15.5)
    rail = s3d.at(side_rail(), x=436, z=15.5)
    twin = s3d.transform(s3d.copy(rail), mirror="x")
    slats = s3d.at(top_slats(), z=75.5)
    ends = s3d.at(end_boards(), z=75.5)
    bottom = s3d.at(bottom_boards(), z=1)
    return s3d.assembly("slatted_platform", middle, rail, twin, slats, ends, bottom)


def middle_support(w=24, d=1490, h=61):
    solid = s3d.box("middle_bearer", w=w, d=d, h=h)
    s3d.material(solid, "pine", color="#b89b73")
    return s3d.group("middle_support", solid)


def side_rail(w=22, d=1490, h=61):
    solid = s3d.box("side_bearer", w=w, d=d, h=h)
    s3d.material(solid, "pine", color="#b89b73")
    return s3d.group("side_rail", solid)


def top_slats(w=897, board_d=57, h=15.5, pitch=143):
    board = s3d.box("cross_board", w=w, d=board_d, h=h)
    s3d.material(board, "pine", color="#b89b73")
    boards = s3d.at(board, on=s3d.grid(nx=1, ny=9, py=pitch))
    return s3d.group("top_slats", boards)


def end_boards(w=897, board_d=83, h=15.5, pitch=1406):
    board = s3d.box("end_board", w=w, d=board_d, h=h)
    s3d.material(board, "pine", color="#b89b73")
    boards = s3d.at(board, on=s3d.grid(nx=1, ny=2, py=pitch))
    return s3d.group("end_boards", boards)


def bottom_boards(w=895, board_d=52, end_d=81, h=16, middle_pitch=144, end_pitch=1410):
    board = s3d.box("bottom_cross_board", w=w, d=board_d, h=h)
    s3d.material(board, "pine", color="#b89b73")
    middle = s3d.at(board, on=s3d.grid(nx=1, ny=3, py=middle_pitch))
    end = s3d.box("bottom_end_board", w=w, d=end_d, h=h)
    s3d.material(end, "pine", color="#b89b73")
    ends = s3d.at(end, on=s3d.grid(nx=1, ny=2, py=end_pitch))
    return s3d.group("bottom_boards", middle, ends)
