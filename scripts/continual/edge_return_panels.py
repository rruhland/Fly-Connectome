"""CL1992. Setup laws and enrollment are evaluator inputs only."""
import numpy as np
from . import speed_curve_panels as earlier, field_court as c

World = earlier.World
PRESSURE = ("tilted", "spin", "reinforce", "conflict", "weak_tilt", "weak_spin")
CHANGES = ("orientation", "elasticity", "velocity", "response")
DROPS = 6


def world(p,seed,shifted,name,prefix):
    n = len(p)
    return World(p,tuple(100*seed+j for j in range(n)),(100*seed,)*n,(shifted,)*n,
                 name,f"{prefix}-{seed}")


def steady(i):
    seed = 199450+i
    rng = np.random.default_rng(seed)
    name = earlier.GROUPS[i%10]
    p = earlier.make(rng,name,DROPS)
    return world(p,seed,i//10 in (1,4,7),name,"steady")


def orient(p,angles):
    return np.stack([c.stationary(row,row[115:118],row[118:121],row[138:141],tilt=angle)
                     for row,angle in zip(p,np.broadcast_to(angles,len(p)),strict=True)])


def pressure(i):
    seed = 199570+i
    rng = np.random.default_rng(seed)
    name = PRESSURE[i%len(PRESSURE)]
    k = i//len(PRESSURE)
    setting = "weak" if name.startswith("weak") else "lively" if k//2%2==0 else "nonlinear"
    p = earlier.make(rng,setting,DROPS)
    sign = (-1.)**k
    # Plus y drift can come from a positive tip angle or negative spin.
    if name in ("spin","weak_spin"):
        tilt,spin = 0.,-24.
    elif name in ("tilted","weak_tilt"):
        tilt,spin = 4.,0.
    elif name=="reinforce":
        tilt,spin = 2.5,-14.
    else:
        tilt,spin = 3.,20.
    p[:,138] = sign*spin+rng.uniform(-3.,3.,len(p))
    p = orient(p,np.deg2rad(sign*tilt))
    return world(p,seed,k in (2,3,8,9),name,"pressure")


def switch(i):
    seed = 199650+i
    rng = np.random.default_rng(seed)
    name = CHANGES[i%len(CHANGES)]
    k = i//len(CHANGES)
    s = (-1.)**k
    reverse = k>=2
    p = earlier.make(rng,"lively",12)
    window = np.arange(12)//4==1
    if name=="orientation":
        p = orient(p,np.deg2rad(2.7*s)*np.where(window,-1.,1.))
    elif name=="velocity":
        p = orient(p,0.)
        p[:,138] = np.where(window,24.*s,-24.*s)+rng.uniform(-3.,3.,12)
    else:
        p = orient(p,s*.037)
        if reverse:
            window = ~window
        if name=="elasticity":
            p[window,109] = rng.uniform(.54,.61)
        elif name=="response":
            q = earlier.make(rng,"quick",12)
            for area in (slice(31,107),slice(128,138),slice(144,192)):
                p[window,area] = q[window,area]
    return world(p,seed,k in (1,2),name,"switch")


def roster(name):
    if name=="steady":
        return [steady(i) for i in range(100)]
    if name=="pressure":
        return [pressure(i) for i in range(60)]
    if name=="switch":
        return [switch(i) for i in range(16)]
    if name=="earlier":
        return earlier.panel("steady")
    if name=="images":
        return [steady(i) for i in (0,11,2,13,4,17)]
    raise ValueError(name)
