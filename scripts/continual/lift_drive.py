"""CL170. Interventions on CL161 around its original target."""
from pathlib import Path
import numpy as np
from . import pan_drive as base

ROOT = Path('artifacts/cl170_lift_drive')
ROLES = ('pan','lift','drive','both')
use = base.use
pose = base.pose


def target(f,role,limits):
    q,v,t = base.target(f,'pan',limits)
    if role in ('lift','both'):
        q[4] += .1*np.sign(q[0])
    if role in ('drive','both'):
        v[0] += .012*np.sign(v[0])
    return q,v,t


if __name__=='__main__':
    import sys
    from . import drive_trials
    drive_trials.batch(sys.modules[__name__])
