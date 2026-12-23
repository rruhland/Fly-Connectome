"""Measure apparent vertical arcs after a desk drop from public sightings alone.

The table camera can show a reversal near the blade and a subsequent apex.
Neither that observation nor the estimated height proves paddle contact.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Arc:
    stamp: float
    apex: float
    height: float
    plane: float


def _fit(t,z):
    # Short observed portions either side of a velocity discontinuity.
    # Times relative to the last incoming mark keep this well conditioned.
    y = z+4.905*t*t
    dt = t-t.mean()
    speed = dt@y/(dt@dt)
    origin = y.mean()-speed*t.mean()
    if np.max(abs(y-origin-speed*t))>.012:
        return None
    return origin,speed


def _arcs(t,z):
    for i in range(1,len(t)-3):
        # Split at the gap between two observations. The closest measured
        # point may lie either before or after the reversal.
        if z[i]>.115 or z[i-1]-z[i]<.008 or z[i+2]-z[i+1]<.008:
            continue
        j = i+2
        while j+1<len(t) and z[j+1]>z[j] and t[j]-t[i]<.40:
            j += 1
        if j+1>=len(t) or z[j+1]>=z[j] or z[j]-z[i]<.02:
            continue
        incoming = slice(max(0,i-2),i+1)
        outgoing = slice(i+1,j+2)
        before = _fit(t[incoming]-t[i],z[incoming])
        after = _fit(t[outgoing]-t[i],z[outgoing])
        if before is None or after is None:
            continue
        a,u = before
        b,v = after
        if v-u<.85:
            continue
        dt = (a-b)/(v-u)
        if not -.005<=dt<=t[i+1]-t[i]+.005:
            continue
        plane = a+u*dt-4.905*dt**2
        apex = t[i]+v/9.81
        if not (-.055<=plane<=.085 and -.050<=apex-t[j]<=.050 and
                t[i+1]<apex<t[j+1]+.008 and u-9.81*dt<-.32 and v-9.81*dt>.65):
            continue
        height = z[j]-plane
        if .045<=height<.46:
            yield Arc(float(t[i]+dt),float(apex),float(height),float(plane))


def arcs(samples,center,active):
    """Require an observed fall, rise and turn. Never join a long occlusion."""
    if active is None:
        return []
    last = None
    segments = []
    for row in samples:
        t = row["stamp"]
        if not np.isfinite(t) or last is not None and t<=last:
            raise ValueError("Expected increasing frame times")
        last = t
        if t<active-.16 or row["point"] is None:
            continue
        z = row["point"][2]-center[2]
        if not np.isfinite(z):
            raise ValueError("Invalid optical height")
        if not segments or t-segments[-1][-1][0]>.108:
            segments.append([])
        segments[-1].append((t,z))
    found = []
    for segment in segments:
        for arc in _arcs(*np.array(segment).T):
            if arc.stamp>=active-.035 and (not found or arc.stamp>found[-1].apex+.025):
                found.append(arc)
    return found


def first_rise(samples,center,active):
    """Return the first near-plane rise and whether an apex was observed.

    For a ball leaving the field on ascent, only trust a lower bound
    sufficient to show excess height. Never credit it as a completed arc.
    """
    found = arcs(samples,center,active)
    if active is None:
        return None
    if found and found[0].stamp-active<.235:
        return found[0].height,True
    points = [(s["stamp"]-active,s["point"][2]-center[2]) for s in samples
              if s["point"] is not None and -.12<=s["stamp"]-active<.52]
    for i in range(1,len(points)-3):
        t,z = points[i]
        if not (-.035<=t<.235 and -.04<z<.09 and points[i-1][1]-z>.02
                and t-points[i-1][0]<.09):
            continue
        for j in range(i+1,len(points)):
            dt = points[j][0]-points[j-1][0]
            dz = points[j][1]-points[j-1][1]
            if dt>.09 or not 0<dz<3.6*dt:
                break
            if j>=i+3 and points[j][1]-z>.2:
                return float(points[j][1]-z),False
    return None


def damping(previous,rise):
    """Adapt pitch amplitude between drops. Only attenuate existing actions."""
    if not 0.<=previous<=1.:
        raise ValueError("Expected a unit damping fraction")
    if rise is None:
        return previous
    height,complete = rise
    if not np.isfinite(height) or height<0:
        raise ValueError("Invalid observed rise")
    if not complete and height<=.2:
        return previous
    delta = (height-np.clip(height,.14,.18))/.085
    return float(np.clip(previous+delta,0.,1.))


def report(samples,center,active):
    """Summarize complete camera arcs only. Missing evidence remains unknown."""
    found = arcs(samples,center,active)
    if not found:
        return None
    return dict(rise_mm=[round(1000*x.height) for x in found],
                reversal_ms=[round(1000*(x.stamp-active)) for x in found],
                apex_ms=[round(1000*(x.apex-active)) for x in found])
