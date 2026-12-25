"""CL1022. Infer impact locations in time from a change in vertical velocity."""
from pathlib import Path
from statistics import mean

GRAVITY = Path('artifacts/cl666_motion_frame/results.json')
ROOT = Path('artifacts/cl1022_seen_contact')


def crossing(window,g):
    # Remove the common quadratic. The two sides are locally straight.
    origin = window[2][0]
    values = [(t-origin,z+.5*g*(t-origin)**2) for t,z in window]
    def line(v):
        t,z = zip(*v)
        center = mean(t)
        b = sum((u-center)*h for u,h in v)/sum((u-center)**2 for u in t)
        a = mean(z)-b*center
        return a,b,sum((a+b*u-h)**2 for u,h in v)
    choices = []
    for split in (2,3):
        a,b,c = line(values[:split])
        x,y,z = line(values[split:])
        if b>=0 or y<=0:
            continue
        t = (a-x)/(y-b)
        if values[split-1][0]-.008<=t<=values[split][0]+.008:
            choices.append((c+z,origin+t))
    return min(choices)[1] if choices else None


def lows(packets,g,delay):
    points = []
    reads = []
    for t,obs in packets:
        for sample in obs:
            if not sample:
                continue
            assert sample['t']<=t+1e-8
            points.append((sample['t']-delay,sample['z']))
            reads.append(t)
    result = []
    for i in range(2,len(points)-2):
        t,z = points[i]
        if z>=min(.076,points[i-1][1],points[i+1][1]):
            continue
        window = points[i-2:i+3]
        estimate = None
        if max(q[0]-p[0] for p,q in zip(window,window[1:]))<=.085:
            estimate = crossing(window,g)
        result.append(dict(time=estimate,minimum=t,available=reads[i+2]))
    return result
