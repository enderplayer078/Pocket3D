import sand3d as s3d


def paddle():
    body = s3d.at(paddle_body(), y=-37.03, z=0.0175)
    return s3d.assembly("paddle", body)


def paddle_body(w=55.79, d=300.3, h=6.141, grip=19, shoulder=59.03, head_start=83.03, corner=10, tip_length=14, edge=0.8):
    outline = s3d.poly([
        (-grip/2, shoulder),
        (-grip/2, -d/2+tip_length),
        s3d.spline([(-grip/2, -d/2+tip_length), (-grip/4, -d/2+2), (0, -d/2), (grip/4, -d/2+2), (grip/2, -d/2+tip_length)]),
        (grip/2, shoulder),
        (w/2, head_start),
        (w/2, d/2-corner),
        s3d.tangent_arc(to=(w/2-corner, d/2)),
        (-w/2+corner, d/2),
        s3d.tangent_arc(to=(-w/2, d/2-corner)),
        (-w/2, head_start)
    ])
    body = s3d.extrude("paddle_skin", outline, h=h)
    body = s3d.fillet(body, r=edge, edges="top bottom")
    s3d.material(body, kind="brushed_steel", color="#999999")
    return s3d.group("paddle_body", body)
