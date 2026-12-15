"""CL172. Coordinated flexion through the original side target."""
from pathlib import Path
from . import lift_drive as base

ROOT = Path('artifacts/cl172_flex_drive')
ROLES = ('pan','lift','flex','both')
use = base.use
pose = base.pose


def target(f,role,limits):
    q,v,t = base.target(f,'lift' if role in ('lift','both') else 'pan',limits)
    if role in ('flex','both'):
        v[1:4] = [.042,.042,.038]
    return q,v,t


if __name__=='__main__':
    import sys
    from . import drive_trials
    drive_trials.batch(sys.modules[__name__])
