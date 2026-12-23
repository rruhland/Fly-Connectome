"""Estimate transverse motion in the registered table view without camera extrinsics."""
from collections import deque

import numpy as np


def early_drift(samples,marks,active,blade):
    """First visible rise lasting 80 ms. Return decision time and projected lateral offset.

    Predict in the table image only, 240 ms after the observed low point.
    Use a fixed horizon to avoid fitting gravity from two or three frames.
    """
    if active is None:
        return None
    x,y,r = blade
    prev = low = None
    for row,(_,ball,_) in zip(samples,marks,strict=True):
        t = row["stamp"]-active
        if t>.40:
            break
        if (t<-.16 or row["point"] is None or ball is None or
                not .14*r<ball[2]<.45*r or abs(ball[0]-x)>1.6*r):
            continue
        u,h = (ball[0]-x)/r,(y-ball[1])/r
        if (prev is not None and -.04<t<.235 and -.15<h<1.72 and
                prev[1]-h>.10 and 0<t-prev[0]<=.12):
            low = t,u,h
        prev = t,h
        if low is None:
            continue
        elapsed = t-low[0]
        if .08<=elapsed<=.16 and h-low[2]>.22:
            return row["sampled"],float(u+(.24-elapsed)*(u-low[1])/elapsed)
    return None


def displacement(samples,marks,active,blade):
    """First outgoing displacement relative to the held ball, in blade radii.

    Look for a visible reversal near the paddle and a later mark on that
    flight. Avoid pixel derivatives and never advance on a predicted point.
    """
    if active is None:
        return None
    x,y,r = blade
    rows = []
    for row,(_,ball,_) in zip(samples,marks,strict=True):
        t = row["stamp"]-active
        if (t<-.34 or t>.56 or ball is None or row["point"] is None
                or not .14*r<ball[2]<.45*r or abs(ball[0]-x)>1.6*r):
            continue
        rows.append((t,(ball[0]-x)/r,(y-ball[1])/r))
    if len(rows)<6:
        return None
    time,u,h = np.array(rows).T
    held = u[time<-.055]
    if len(held)<2 or np.ptp(held)>.45:
        return None
    origin = np.median(held)
    for i in range(1,len(rows)-2):
        if (not -.04<time[i]<.235 or not -.15<h[i]<1.72 or
                h[i-1]-h[i]<.10 or time[i]-time[i-1]>.12):
            continue
        after = time-time[i]
        rise = (after>0)&(after<.13)&(h>h[i]+.22)
        if not rise.any():
            continue
        # Use the projected displacement even if the next impact will miss.
        visible = (after>=.12)&(after<=.30)&(h>h[i]-.18)
        if not visible.any():
            return None
        end = np.flatnonzero(visible)[-2:]
        if np.ptp(u[end])>.50:
            return None
        return float(np.clip(np.mean(u[end])-origin,-1.,1.))
    return None


class Drift:
    """Estimate the repeatable part of drift from recent completed attempts."""
    def __init__(self):
        self.values = deque(maxlen=5)

    def observe(self,value):
        self.values.append(value)

    def offset(self):
        valid = [v for v in self.values if v is not None]
        if len(valid)<2:
            return 0.
        center = np.median(valid)
        scatter = np.median(abs(np.asarray(valid)-center))
        reliable = abs(center)-.6*scatter-.035
        return float(-np.sign(center)*np.clip(reliable,0.,.30))
