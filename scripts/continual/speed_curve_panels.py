"""CL1981. Evaluator-only settings, new cameras and unannounced law changes."""
import numpy as np
from . import speed_curve_calibration as c

World = c.earlier.World
GROUPS = (*c.GROUPS,"slow_weak","slow_nonlinear")
SHIFTS = ("shape_moderate","shape_dissipative","body","elasticity")
FITTED = (*GROUPS[:5],*GROUPS[8:])
VIEWS = ("steady","switch","sparse","images","earlier")


def make(rng,label,n):
    if label in c.GROUPS:
        return c.draw(rng,c.GROUPS.index(label),n)
    if label not in GROUPS:
        raise ValueError(label)
    p = c.draw(rng,c.GROUPS.index("delayed"),n)
    if label=="slow_weak":
        p[:,109] = rng.uniform(.53,.63)
    else:
        p[:,142] = rng.uniform(.30,.58)
        p[:,143] = rng.uniform(.016,.052)
    return p


def steady(index):
    seed = 198510+index
    rng = np.random.default_rng(seed)
    name = GROUPS[index%10]
    changed = index//10 in (1,4,7)
    p = make(rng,name,6)
    return World(p,tuple(100*seed+j for j in range(6)),(100*seed,)*6,(changed,)*6,
                 name,f"fresh-{index}")


def ratio_at(damping,recoil,speed=1.9,radius=.016):
    """Match the CL1953 nonlinear law locally, for the scorer only."""
    b = damping*speed
    limit = np.log1p(b)-b
    lo,hi = 0.,min(1.,1./b)
    for _ in range(48):
        t = .5*(lo+hi)
        if np.log1p(-b*t)+b*t>limit:
            lo = t
        else:
            hi = t
    loss = recoil*(1.+4.*(radius/.076)**2)
    return (.5*(lo+hi)-loss)/(1.+loss)


def swap(index):
    seed = 198670+index
    rng = np.random.default_rng(seed)
    name = SHIFTS[index%4]
    reverse = index//4%2==1
    selector = np.arange(12)//4==1
    if reverse:
        selector = ~selector
    if name.startswith("shape"):
        p = make(rng,"nonlinear" if name=="shape_moderate" else "dissipative",12)
        p[selector,109] = ratio_at(*p[0,142:144])
        p[selector,142:144] = 0.
    elif name=="body":
        p = make(rng,"lively",12)
        q = make(rng,"quick",12)
        for region in (slice(31,107),slice(128,138),slice(144,192)):
            p[selector,region] = q[selector,region]
    else:
        p = make(rng,"lively",12)
        p[selector,109] = rng.uniform(.53,.62)
    return World(p,tuple(100*seed+j for j in range(12)),(100*seed,)*12,
                 (index//4 in (2,5),)*12,name,f"switch-{index}")


def panel(name):
    if name=="steady":
        return [steady(i) for i in range(100)]
    if name=="switch":
        return [swap(i) for i in range(24)]
    if name=="sparse":
        return [steady(i) for i in range(30)]
    if name=="images":
        return [steady(i+10*(i%2)) for i in (0,1,2,3,4,7,8,9)]
    if name=="earlier":
        return c.earlier.roster("steady")
    raise ValueError(name)
