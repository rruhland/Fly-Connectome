"""CL1015. Retrospective drift from a witnessed passive rebound. No control output."""
from pathlib import Path
from statistics import median
import numpy as np

from .arc_drift import estimate,drift

ROOT = Path('artifacts/cl1015_quiet_flight')


def arc_lesson(frames,slope):
    # No permission signals are synthesized or altered. Even a near-paddle
    # descent teaches nothing unless followed by a rise and a second fall.
    for d in frames:
        gate = d['gate']
        if not gate['evidence'] or not gate['continuity']:
            continue
        a,b = gate['continuity']
        if a['began'] is not None and b['began'] is not None and not (a['broken'] or b['broken']):
            start = a['began']
            break
    else:
        return None
    points = [(d['gate']['stamp'],*d['ball']) for d in frames if d['ball']]
    radius = median(p[3] for p in points[:5])
    marks = []
    for d in frames:
        g,b,f = d['gate'],d['ball'],d['face']
        if g['stamp']>=start:
            gap = (f[1]-b[1])/radius if b and f else None
            dx = (b[0]-f[0])/radius if b and f else None
            marks.append(drift.eye.Mark(1000*(g['stamp']-start),1000*(g['read']-start),gap,dx))
    out = estimate(marks)
    if out is None:
        return None
    moving = [p for p in points if p[0]>=start]
    incoming = None
    for i in range(1,len(moving)-1):
        if moving[i][2]>max(moving[i-1][2],moving[i+1][2]):
            if i>=4:
                t,x,y,_ = np.array(moving[:i]).T
                design = np.column_stack((np.ones(i),t,y))
                beta,_,rank,_ = np.linalg.lstsq(design,x,rcond=None)
                if rank==3:
                    incoming = float(beta[1]/radius)
            break
    return dict(drift=out,incoming=incoming,original=out/slope,adjusted=(out-(incoming or 0.))/slope)


def passive(frames,issued,origin,slope):
    if any(d['gate']['verified'] for d in frames) or not issued or any(q!=origin for q in issued):
        return None
    return arc_lesson(frames,slope)
