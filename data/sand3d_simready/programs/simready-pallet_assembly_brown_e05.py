import sand3d as s3d


def palletized_blocks():
    base=s3d.at(pallet(), x=-13, y=3, z=4)
    stack=s3d.at(block_stack(), x=-13, y=3, z=146)
    return s3d.assembly("palletized_blocks", base, stack)


def pallet(w=1000,d=1200,h=142,rail=100,board=20,bearer=80):
    rails=s3d.at(s3d.box("rails",w=rail,d=d,h=board),on=s3d.grid(nx=3,px=(w-rail)/2))
    feet=s3d.at(s3d.box("feet",w=rail,d=bearer,h=h-3*board+2),on=s3d.grid(nx=3,ny=3,px=(w-rail)/2,py=(d-bearer)/2),z=board-1)
    cross=s3d.at(s3d.box("bearers",w=w,d=bearer,h=board+2),on=s3d.grid(nx=1,ny=3,py=(d-bearer)/2),z=h-2*board-1)
    deck=s3d.at(s3d.box("deck",w=rail,d=d,h=board+1),on=s3d.grid(nx=8,px=(w-rail)/7),z=h-board-1)
    solid=s3d.join(rails[0],rails[1:],feet,cross,deck)
    s3d.material(solid,"pine",color="#ad875b")
    return s3d.group("pallet",solid)


def block_stack(w=984,d=1190,course=164,gap=8,inset=4,upper=155,notch=100,cap=40,brick=360,seam=40):
    solids=[]
    for level in range(3):
        width=w-inset*level
        depth=d-inset*level/2
        z=level*course
        if level % 2 == 0:
            for row in range(2):
                length=depth/2+(seam if row == 0 else -seam)
                solids.append(stack_block(bw=brick-gap,bd=length-gap,bh=course-gap,x=-width/2+brick/2,y=(-depth/2+length/2 if row == 0 else depth/2-length/2),z=z))
            for row in range(3):
                length=brick if row<2 else depth-2*brick
                y=-depth/2+brick*(row+1/2) if row<2 else depth/2-length/2
                solids.append(stack_block(bw=width-brick-gap,bd=length-gap,bh=course-gap,x=brick/2,y=y,z=z))
            if level == 0:
                solids.append(stack_block(bw=brick-2*gap,bd=depth-2*gap,bh=course-gap,x=-width/2+brick/2,z=z))
                solids.append(stack_block(bw=(width-brick)/2-2*gap,bd=depth-brick-2*gap,bh=course-gap,x=width/2-(width-brick)/4,y=brick/2,z=z))
            else:
                solids.append(stack_block(bw=width-brick-2*gap,bd=depth-2*gap,bh=course-gap,x=brick/2,z=z))
        else:
            for row in range(2):
                length=depth/2+(-cap if row == 0 else cap)
                solids.append(stack_block(bw=brick-gap,bd=length-gap,bh=course-gap,x=width/2-brick/2,y=(-depth/2+length/2 if row == 0 else depth/2-length/2),z=z))
            for row in range(2):
                solids.append(stack_block(bw=width-brick-gap,bd=brick-gap,bh=course-gap,x=-brick/2,y=depth/2-brick*(row+1/2)+(cap/4 if row == 0 else -cap/2),z=z))
                solids.append(stack_block(bw=(width-brick)/2-gap,bd=depth-2*brick-cap-gap,bh=course-gap,x=-width/2+(width-brick)*(row+1/2)/2,y=-brick-cap/2,z=z))
        solids.append(stack_block(bw=width-2*gap,bd=depth-2*gap,bh=gap+2,z=(level+1)*course-gap-1))
    width=w-6*inset
    depth=d-8*inset
    for level in range(2):
        blocks=[]
        for col in range(3):
            for row in range(4):
                bw=width/3
                bd=depth/4
                y=(row-3/2)*depth/4
                if col == 0 and row in (1,2) and level:
                    bw-=notch
                    bd+=cap
                    y-=cap
                if col == 0 and row == 3 and level:
                    bw-=cap
                    bd+=cap
                    y-=cap/4
                if col == 0 and row == 0 and level:
                    continue
                blocks.append(stack_block(bw=bw-gap,bd=bd-gap,bh=upper-gap,x=(col-1)*width/3+(width/3-bw)/2,y=y,z=3*course+level*upper))
        core=stack_block(bw=width-2*gap,bd=depth-2*gap,bh=upper-2*gap if level else upper+gap,z=3*course+level*upper)
        if level:
            core=s3d.cut(core,stack_block(bw=notch+gap,bd=depth/2+cap,bh=upper+gap,x=-width/2+notch/2,y=-cap,z=3*course+level*upper))
            core=s3d.cut(core,stack_block(bw=width/3,bd=depth/4-2*cap,bh=upper,x=-width/3,y=-depth/2+(depth/4-2*cap)/2,z=3*course+level*upper))
            core=s3d.cut(core,stack_block(bw=cap+gap,bd=depth/4,bh=upper,x=-width/2+cap/2,y=depth*3/8,z=3*course+level*upper))
            blocks.append(stack_block(bw=width/3-gap,bd=depth-gap,bh=upper-notch,x=-width/3,z=3*course+upper))
        solids.append(s3d.join(core,blocks))
    solids.append(stack_block(bw=2*(brick-2*cap),bd=brick-notch,bh=cap,x=-brick/3,y=brick+cap-gap,z=3*course+2*upper-gap))
    solid=s3d.join(solids[0],solids[1:])
    solid=s3d.cut(solid,stack_block(bw=width/3-gap,bd=2*gap,bh=2*upper,x=0,y=depth/4-cap/2,z=3*course))
    s3d.material(solid,"concrete",color="#92918b")
    bands=s3d.at(binding_bands(),y=22.5,z=-28)
    return s3d.group("block_stack",solid,bands)


def stack_block(bw,bd,bh,z,x=None,y=None):
    return s3d.at(s3d.box("block",w=bw,d=bd,h=bh),x=x,y=y,z=z)


def binding_bands(w=1006,d=670,h=868,t=3,band=19,shoulder=100,step=40,lower=520):
    pieces=[]
    for row in range(2):
        top_h=h-step if row == 0 else h
        y=(row-1/2)*(d-band)
        points=[(-w/2,0), (w/2,0), (w/2-step/2,lower), (w/2-step,top_h), (-w/2+shoulder,top_h), (-w/2+step/2,lower), (-w/2,0)]
        outer=s3d.extrude("strap",s3d.poly(points[:-1]),h=band)
        inner=s3d.extrude("strap_clearance",s3d.offset(s3d.poly(points[:-1]),t=-t),h=band+2)
        inner=s3d.at(inner,z=-1)
        strap=s3d.cut(outer,inner)
        pieces.append(s3d.at(strap,y=y+band/2,rx=90))
    solid=s3d.group("binding_bands",pieces)
    s3d.material(solid,"plastic",color="#404139")
    return solid
