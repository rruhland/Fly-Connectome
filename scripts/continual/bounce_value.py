"""CL1349. Estimate the value of a completed motion from side-camera observations."""
from statistics import median
from .arc_crossing import intersect,eye


def read(detections):
    """Return estimated rise after each of two lows following the initial drop."""
    points = eye.sim_marks(detections)
    missing = [None,None]
    if not points:
        return missing
    held = []
    heights = {}
    for d in detections:
        if d['gate']['verified']:
            begin = d['gate']['read']
            break
        if len(held)<5:
            if d['face'] and d['ball']:
                held.append(d['ball'][2])
            else:
                held.clear()
    else:
        return missing
    if len(held)!=5 or median(held)<=0:
        return missing
    scale = 20/median(held)
    for d in detections:
        if d['ball'] and d['gate']['read']>=begin:
            heights[1000*(d['gate']['stamp']-begin)] = -d['ball'][1]*scale
    valid = [p for p in points if p.gap is not None and p.dx is not None]
    lows = [b.frame for a,b,c in zip(valid,valid[1:],valid[2:]) if b.gap<min(3.8,a.gap,c.gap)]
    out = []
    for i in (1,2):
        if len(lows)<=i:
            out.append(None)
            continue
        dt = [p.frame for p in valid if p.frame>lows[i-1] and abs(p.frame-lows[i])<=148]
        arc = intersect([t-lows[i] for t in dt],[heights[t] for t in dt])
        out.append(arc)
    return out
