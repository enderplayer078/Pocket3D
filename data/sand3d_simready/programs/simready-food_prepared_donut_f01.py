import sand3d as s3d

def doughnut():
    base=s3d.at(dough_body(),x=-0.3,y=-0.7,z=0)
    return s3d.assembly('doughnut',base)

def dough_body(radius=31.5, radial=16.5, h=37, depth_scale=1.025):
    profile=s3d.spline([(radius,0),(radius+radial*0.7,h*0.08),(radius+radial,h*0.32),(radius+radial*0.88,h*0.5),(radius+radial,h*0.66),(radius+radial*0.7,h*0.89),(radius,h),(radius-radial*0.65,h*0.92),(radius-radial,h*0.53),(radius-radial*0.7,h*0.18)],closed=True)
    solid=s3d.scale(s3d.revolve('pastry',profile),s=(1,depth_scale,1))
    s3d.material(solid,'plastic',color='#bb7838',roughness=0.85)
    coat=s3d.at(icing(),x=-2,y=1.5,z=0)
    return s3d.group('dough_body',solid,coat)

def icing(radius=31.5, radial=16.8, h=37.5, edge=19, t=1.2, depth_scale=1.035):
    profile=s3d.spline([(radius+radial*0.9,edge),(radius+radial,h*0.66),(radius+radial*0.7,h*0.89),(radius,h),(radius-radial*0.65,h*0.92),(radius-radial,h*0.53),(radius-radial+t,h*0.53),(radius-radial*0.65,h*0.92-t),(radius,h-t),(radius+radial*0.7-t,h*0.89-t),(radius+radial-t,h*0.66),(radius+radial*0.9-t,edge)],closed=True)
    coat=s3d.scale(s3d.revolve('chocolate',profile),s=(1,depth_scale,1))
    s3d.material(coat,'plastic',color='#542b1c',roughness=0.38)
    return s3d.group('icing',coat)