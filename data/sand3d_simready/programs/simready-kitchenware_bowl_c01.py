import sand3d as s3d


def bowl():
    shell = s3d.at(bowl_shell(), x=1.619, y=0.9492)
    return s3d.assembly("bowl", shell)


def bowl_shell(base_r=25, foot_r=40, foot_h=14, floor_h=22, rim_r=73.3, height=62.89):
    outline = s3d.poly([(0, 0), (base_r, 0), s3d.spline([(base_r, 0), (29, 1), (39, 8), (foot_r, foot_h)]), s3d.spline([(foot_r, foot_h), (55, 24), (63, 33), (69, 46), (rim_r, 60.5)]), s3d.spline([(rim_r, 60.5), (72, height), (69, 62), (67, 58)]), s3d.spline([(67, 58), (61, 46), (49, 33), (35, 27), (0, floor_h)]), (0, 0)])
    body = s3d.revolve("bowl_body", outline)
    s3d.material(body, kind="ceramic", color="#b4b0a7", roughness=0.3)
    return s3d.group("bowl_shell", body)
