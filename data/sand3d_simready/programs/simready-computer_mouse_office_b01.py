import sand3d as s3d


def mouse():
    root = s3d.at(mouse_and_pad(), z=0)
    return s3d.assembly("mouse", root)


def mouse_and_pad(w=254, d=191, t=2, corner=15, recess_l=35, recess_w=9, recess_y=17, recess_z=35, slope=-23):
    pad = s3d.extrude("pad", s3d.rect(w=w, d=d, r=corner), h=t)
    s3d.material(pad, "rubber", color="#292b30")
    shell = s3d.loft("shell",
        s3d.station(z=t, w=57, d=96, y=-5, n=2.6),
        s3d.station(z=11, w=61, d=107, y=-3, n=2.7),
        s3d.station(z=22, w=61, d=93, y=-5, n=2.3),
        s3d.station(z=30, w=56, d=78, y=-4, n=1.6),
        s3d.station(z=38, w=28, d=35, y=-11, n=1.8),
        s3d.station(z=41, w=1, d=5, y=-10, n=2))
    frame = s3d.local(shell, y=recess_y, z=recess_z, rx=slope, rz=90)
    s3d.pocket(shell, s3d.slot(l=recess_l, d=recess_w), depth=t, on=frame)
    s3d.material(shell, "plastic", color="#42464b")
    button = s3d.at(s3d.dome("oval_button", d=recess_w-t, h=t), y=recess_y-recess_w, z=recess_z+t, rx=slope)
    s3d.material(button, "plastic", color="#24272a")
    wheel = s3d.at(scroll_wheel(), y=28, z=14)
    root = s3d.group("mouse_and_pad", pad, shell, button, wheel)
    s3d.joint("joint_sm_wheel_b01_joint_00", wheel, s3d.local(root, x=0, y=28, z=23), kind="revolute", axis="+X", range=(-3.1, 3.1))
    return root


def scroll_wheel(w=6, d=20, h=19):
    wheel = s3d.at(s3d.cylinder("wheel", d=h, h=w), ry=90, x=-w/2, z=h/2)
    s3d.material(wheel, "rubber", color="#161719")
    return s3d.group("scroll_wheel", wheel)
