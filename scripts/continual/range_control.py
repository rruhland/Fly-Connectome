"""CL261. Request a signed change to ball departure from a practiced movement."""
import numpy as np
from . import pose_recall as path

REQUEST = np.array([0.,.65,.50])
ROLES = ('unchanged','coupled','reverse','angle','rate')


def lever(arm,q,n,point):
    """From the learned rotary body map, normal speed per joint speed."""
    p = arm.pose(q)[0]
    jac = arm.tangent(q)
    return n@jac[:3]-np.sign(p[4])*(point-p[:3])@jac[3:]


def adjustment(bank,j,f,arm):
    normal = bank['normal'][j]
    along = normal@REQUEST
    turn = (REQUEST-along*normal)/bank['impulse'][j]
    pose = bank['readout'][j,:,3:]@turn
    # First-order change in n dot v from changing n also changes the impulse.
    x,v,_ = path.project(f,bank['x'][j:j+1,1])
    speed = along/1.935+turn@v[0]
    axis = lever(arm,bank['goal'][j],normal,x[0])
    rate = (speed/60.)*axis/(axis@axis+1.e-8)
    return pose,rate


def tapes(bank,f,h,arm,n):
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    j,goal,tick = path.retrieve(bank,f,initial,'metric')
    pose,rate = adjustment(bank,j,f,arm)
    outputs = []
    for a,b in ((0,0),(1,1),(-1,-1),(1,0),(0,1)):
        velocity = np.clip(bank['rate'][j]+b*rate,-.069,.069)
        outputs.append(path.motion(goal+a*pose[:5],velocity,tick+60*a*pose[5],initial[5:],bank['limits'],n))
    return j,np.stack(outputs)
