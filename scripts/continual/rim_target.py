"""CL1605. Direct pose, clock and impact drive on off-centre approaches."""
from pathlib import Path

import numpy as np

from . import intercept_memory as motor, free_intercept as flight

ROOT = Path('artifacts/cl1605_rim_target')
LOCK = 'dc37e6f652f3debef68b72010a71dc33e6188215e278e8b4509d50103dad5951'
ROLES = ('original','coupled','half','firm','soft','early','late','fixed','unchanged',
         'pose','clock','drive','opposite')
ELIGIBLE = ROLES.index('pose')


def geometry(arm,shift,q,f,offset):
    z = np.zeros((1,12))
    z[0,10] = offset/6.
    x,velocity,_ = flight.target(f,z)
    p = arm.pose(q)[0]
    n = -p[3:]
    g = x[0]-p[:3]-shift
    transverse = g-n*(n@g)
    return transverse,g,n,velocity[0]


def baseline(bank,f):
    idx,w = motor.address(bank[0],f)
    return w@bank[1][idx]


def proposed(info,role):
    c,q,limits,arm,shift,f,data = info
    if role not in ROLES:
        raise ValueError(role)
    radius = np.linalg.norm(data[0])
    if radius<=.055 or role=='original':
        return c.copy()
    tangent,g,n,velocity = data
    jac = arm.tangent(q)
    # Moving the clock moves the ball. Preserve normal depth to first order.
    travel = np.column_stack((jac[:3],-velocity/60.))
    tilt = np.column_stack((-jac[3:],np.zeros(3)))
    plane = n@travel-g@tilt
    lo,hi = limits[1:,:5]
    stiffness = np.where(np.minimum(hi-q,q-lo)<.022,4.,.045)
    preference = dict(early=-2.,late=2.).get(role,0.)
    penalty = dict(firm=.36,soft=.055).get(role,.15)
    scale = .012 if role in ('early','late') else .006
    regularizer = np.diag(np.r_[stiffness,scale])
    system = np.vstack([travel,5.*plane,penalty*tilt,regularizer])
    rhs = np.r_[tangent*(1.-.040/radius),np.zeros(9),scale*preference]
    cols = 5 if role=='fixed' else 6
    a = system[:,:cols]
    step = np.linalg.solve(a.T@a,a.T@rhs)
    factor = dict(half=.5,opposite=-1.).get(role,1.)
    dq = factor*np.clip(step[:5],-.32,.32)
    dt = factor*np.clip(step[5],-3.,3.) if cols==6 else 0.
    target = np.clip(q+dq,lo,hi)
    dq = target-q
    _,new_gap,new_n,new_v = geometry(arm,shift,target,f,c[10]+dt)
    new_j = arm.tangent(target)
    # Approximate departure at the point of contact. Changing the blade
    # angle changes both tangential position and the normal drive needed.
    axis = np.array([0.,1.,1.])
    old_drive = 60.*plane[:5]@c[5:10]
    old_exit = .9*velocity+n*(1.89*old_drive-1.79*(velocity@n))
    rates = 60.*(new_n@new_j[:3]-new_gap@new_j[3:])
    new_exit = .9*new_v+new_n*(1.89*(rates@c[5:10])-1.79*(new_v@new_n))
    gain = 1.89*(axis@new_n)*rates
    dv = gain*(axis@(old_exit-new_exit))/(gain@gain+12.**2)
    dv = np.clip(dv,-.018,.018)
    out = c.copy()
    if role not in ('drive','clock'):
        out[:5] += dq
    if role not in ('pose','drive'):
        out[10] += dt
    if role not in ('pose','clock','unchanged'):
        out[5:10] += dv
    return out


def inputs(bank,arm,shift,f,ref,limits):
    c = baseline(bank,f)
    q = ref+c[:5]
    return c,q,limits,arm,shift,f,geometry(arm,shift,q,f,c[10])


def issue(bank,arm,shift,f,ref,limits,role):
    c = proposed(inputs(bank,arm,shift,f,ref,limits),role)
    return motor.decode(c,60*f[2],ref,limits)
