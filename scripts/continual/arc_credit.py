"""CL1861. Retrospective evidence from the side camera and encoder stream only."""
from dataclasses import dataclass
from statistics import median

import numpy as np

from .opening_replay import LEVER

CHANNELS = ("inverse", "height", "constant", "face", "joint", "prior_clock")


@dataclass(frozen=True)
class Frame:
    stamp: float
    ball: float | None
    face: float | None


def sight(detections, mask=None):
    """Stamp in milliseconds. Height increases upward and uses the held radius."""
    held = []
    for d in detections:
        if d["gate"]["verified"]:
            start = d["gate"]["read"]
            break
        if len(held)<5:
            if d["ball"] and d["face"]:
                held.append(d["ball"][2])
            else:
                held.clear()
    else:
        return []
    if len(held)<5 or median(held)<=0:
        return []
    unit = -20./median(held)
    frames = []
    for d in detections:
        if d["gate"]["read"] < start-.10:
            continue
        t = d["gate"]["stamp"]
        if t>d["gate"]["read"]+1.e-9 or (frames and 1000*t<=frames[-1].stamp):
            raise ValueError("Out of order or unavailable image")
        def y(k):
            return None if len(frames)%4==mask or d[k] is None else d[k][1]*unit
        frames.append(Frame(1000*t, y("ball"), y("face")))
    return frames


def lows(frames):
    visible = [(m.stamp, m.ball-m.face) for m in frames if m.ball is not None and m.face is not None]
    found = []
    for a, (t, b), c in zip(visible, visible[1:], visible[2:]):
        if b<min(76.,a[1],c[1]) and (not found or t-found[-1]>85.):
            found.append(t)
    return found


def delay(frames, clock, height):
    """Align the visible blade to its encoder tangent, allowing a constant offset."""
    view = [(m.stamp, m.face) for m in frames if m.face is not None and clock[0]+90<=m.stamp<=clock[-1]]
    if len(view)<6 or np.ptp(height)<4.:
        return 40.
    t, z = np.asarray(view).T
    lags = np.arange(0., 91., 2.)
    residual = z-np.interp(t-lags[:, None], clock, height)
    loss = np.mean(np.abs(residual-np.median(residual, axis=1)[:, None]), axis=1)
    return float(lags[np.argmin(loss+.001*abs(lags-40.))])


def line(x, y):
    """A linear least squares estimate in local time units."""
    u = x-x.mean()
    v = (u@y)/(u@u)
    return y.mean()-x.mean()*v, v


def arc(frames, low, before, after):
    marks = [(m.stamp-low, m.ball) for m in frames if m.ball is not None
             and before<m.stamp<after and 0<abs(m.stamp-low)<=172.]
    if len(marks)<4:
        return None
    dt, y = np.asarray(marks).T
    left, right = dt<0., dt>0.
    if min(sum(left), sum(right))<2 or max(-dt[left].max(),dt[right].min())>85.:
        return None
    z = y+.004905*dt**2
    a, b = line(dt[left],z[left])
    c, d = line(dt[right],z[right])
    if d-b<.1:
        return None
    cut = (a-c)/(d-b)
    approach, outgoing = b-.00981*cut, d-.00981*cut
    if abs(cut)>48. or approach>=0. or outgoing<=0.:
        return None
    return dict(time=low+cut, rise=outgoing**2/.01962, incident=approach, outgoing=outgoing)


def blade(frames, when):
    p = [(m.stamp-when, m.face) for m in frames if m.face is not None and abs(m.stamp-when)<52.]
    if len(p)>=2:
        x, y = np.asarray(p).T
        if min(x)<=0.<=max(x):
            return line(x, y)[1]


def gauge(when, t, z):
    if when-33.<t[0] or when+33.>t[-1]:
        return None
    return (np.interp(when+33.,t,z)-np.interp(when-33.,t,z))/66.


def rebound(hit, speed):
    if hit is None or speed is None:
        return None
    closing = speed-hit["incident"]
    if closing<=0.:
        return None
    ratio = (hit["outgoing"]-speed)/closing
    return ratio if .2<ratio<1.1 else None


def infer(hit, ratio):
    if ratio is not None:
        return (hit["outgoing"]+ratio*hit["incident"])/(1.+ratio)


def episode(detections, readings, mask=None, shift=0.):
    frames = sight(detections, mask)
    clock = np.array([t+shift for t, _, _ in readings])
    q = np.array([a for _, a, _ in readings])
    if len(clock)<2 or np.any(np.diff(clock)<=0.) or not np.isfinite(q).all():
        raise ValueError("Bad encoder stream")
    deadline = next((t for t, _, stop in readings if stop), None)
    z = (q-q[0])@LEVER
    lag = delay(frames,clock,z)
    cuts = lows(frames)
    segments = []
    ratio = None
    for k, t in enumerate(cuts[:6]):
        hit = arc(frames, t, cuts[k-1] if k else -np.inf, cuts[k+1] if k+1<len(cuts) else np.inf)
        if hit is not None:
            face = blade(frames, hit["time"])
            if not k:
                ratio = rebound(hit,face)
            hit.update(face=face, joint=gauge(hit["time"]-lag, clock, z),
                       prior_clock=gauge(hit["time"]-40., clock, z), constant=infer(hit,.70),
                       inverse=infer(hit,ratio), height=1.,
                       eligible=deadline is None or hit["time"]-lag<deadline)
        segments.append(hit)
    return dict(segments=segments, ratio=ratio, lag=lag, cuts=cuts, deadline=deadline)


def count(record, channel):
    if channel not in CHANNELS:
        raise ValueError(channel)
    value = 0
    for hit in record["segments"][1:]:
        if hit is None:
            return value, "missing"
        if not hit["eligible"]:
            return value, "expired"
        if hit["rise"]<45.:
            return value, "short"
        if hit[channel] is None:
            return value, "missing"
        if hit[channel]<=.05:
            return value, "slow"
        value += 1
    return value, "limit" if value==5 else "censored"
