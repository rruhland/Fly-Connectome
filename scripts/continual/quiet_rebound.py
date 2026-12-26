"""CL1132. Read-only rebound estimate from a complete passive camera history."""
from math import isfinite,sqrt
from statistics import median


def estimate(frames,issued,origin,curvature):
    if (not issued or any(q!=origin for q in issued) or not isfinite(curvature) or curvature>=0
        or any(d['gate']['verified'] for d in frames)):
        return None
    seen = [(d['gate']['stamp'],d['face'][1]-d['ball'][1],d['ball'][2])
            for d in frames if d['ball'] and d['face']]
    if len(seen)<10 or any(b[0]<=a[0] for a,b in zip(seen,seen[1:])):
        return None
    radius = median(p[2] for p in seen[:5])
    if radius<=0:
        return None
    start = median(p[1] for p in seen[:5])/radius
    first = None
    for i in range(5,len(seen)-1):
        a,b,c = seen[i-1:i+2]
        if max(b[0]-a[0],c[0]-b[0])>.085:
            first = None
            continue
        if b[1]>=min(a[1],c[1],3.8*radius):
            continue
        if first is None:
            first = i
            continue
        low = seen[first]
        height = start-low[1]/radius
        rise = (max(p[1] for p in seen[first:i+1])-low[1])/radius
        if height<4 or rise<1:
            return None
        ratio = (b[0]-low[0])/(2*sqrt(-2*height/curvature))
        if .4<=ratio<=1.05:
            return dict(ratio=ratio,first=low[0],second=b[0],height=height,rise=rise)
        return None
    return None
