"""CL161. Project the rising ball to the side of the base and sweep forward."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl161_pan_drive')
ROLES = ('pan','no_pan','static','no_refresh')


def use(f,gap):
    return abs(f[0])>=.16 and gap[1]>.096


def target(f,role,limits):
    dt = .13/min(-.5,f[4])
    x = f[0]+.0055+dt*f[3]
    side = 1 if x>=0 else -1
    radius = np.clip(abs(x)-.012,.16,.265)
    pan = -1.52*side
    shoulder = -1.-5.1*(radius-.22)
    q = np.array([pan,shoulder,-1.04,-1.-shoulder,-.737-.88*pan-.09*f[3]])
    v = np.array([-.042*side,.020,.015,.010,0.])
    if role=='static':
        v[:] = 0.
    if role=='no_pan':
        v[0] = 0.
    return q,v,60*(f[2]+dt)+1.5


def pose(q,v,phase,role):
    return q+v*phase


if __name__=='__main__':
    import sys
    from . import drive_trials
    drive_trials.batch(sys.modules[__name__])
