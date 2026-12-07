import sand3d as s3d


def kidney_band():
    band = s3d.at(ribbed_band(), x=0, y=0, z=0)
    return s3d.assembly("kidney_band", band)


def ribbed_band(h=27.6, wall=2, rib=8, pitch=7, rib_h=5,
                end_tip=(-338,-49), end_shoulder=(-310,40),
                crown_start=(-180,111), crown=(0,130), crown_end=(180,112),
                far_shoulder=(310,47), far_tip=(345,-37),
                far_heel=(300,-123), far_bottom=(240,-137),
                hollow_start=(150,-104), hollow=(0,-28), hollow_end=(-100,-34),
                heel=(-200,-127), bottom=(-280,-136)):
    outline = s3d.spline([end_tip, end_shoulder, crown_start, crown, crown_end,
                          far_shoulder, far_tip, far_heel, far_bottom,
                          hollow_start, hollow, hollow_end, heel, bottom], closed=True)
    outer = s3d.extrude("outer_band", outline, h=h)
    void = s3d.extrude("open_centre", s3d.offset(outline, t=-wall), h=h)
    band = s3d.cut(outer, void)
    for i in range(4):
        ledge = s3d.extrude("inside_rib", outline, h=rib_h)
        inside = s3d.extrude("rib_void", s3d.offset(outline, t=-rib), h=rib_h)
        ledge = s3d.cut(ledge, inside)
        ledge = s3d.at(ledge, z=(pitch-rib_h)/2+i*pitch)
        band = s3d.join(band, ledge)
    s3d.material(band, kind="rubber", color="#383838")
    return s3d.group("ribbed_band", band)