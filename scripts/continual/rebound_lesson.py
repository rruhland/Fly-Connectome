"""Use a completed arc and measured motion as a lesson for the next movement."""
from statistics import median
import numpy as np
from . import arc_crossing as arc


def observe(detections,measurements):
    # Camera lock provides the scale, not the model's height or contact events.
    points = arc.eye.sim_marks(detections)
    if not points:
        return None
    held = []
    for d in detections:
        if d['gate']['verified']:
            start = d['gate']['read']
            break
        if len(held)<5:
            if d['ball'] and d['face']:
                held.append(d['ball'][2])
            else:
                held.clear()
    else:
        return None
    scale = 20/median(held)
    absolute = {1000*(d['gate']['stamp']-start):-scale*d['ball'][1] for d in detections
                if d['gate']['read']>=start and d['ball']}
    tape = [(1000*(t-start),q) for t,q in measurements if t>=start-1.e-7]
    if len(tape)<3:
        return None
    t,q = zip(*tape,strict=True)
    result = arc.observe(points,t,q,40,absolute)
    if result is None:
        return None
    velocity = .001*result['speed_mm_s']
    closing = velocity-result['approach']
    if closing<=0:
        return None
    value = (result['departure']-velocity)/closing
    if not np.isfinite(value):
        return None
    return dict(value=value,arc=result)


def update(last,lesson):
    return last if lesson is None else float(np.clip(lesson['value'],.51,.73))
