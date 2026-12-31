"""CL2070. Causal, optical turn diagnostics for one stationary waiting scene.

Times are host seconds. The side marks are already registered and wrist
coordinates already rotated. No image processing, simulator, policy, command
or device interface. A trajectory under external support can match every mark.
"""
from collections import deque
from dataclasses import dataclass
from math import hypot, sqrt

from . import field_vision as fv


@dataclass(frozen=True)
class Turn:
    crossing: float
    incoming: float
    apparent_ratio: float
    wrist_rose: bool


def _fit(a, b, c):
    """Fit a falling arc. Time zero is the last mark, positive y is up."""
    t = [a[0]-c[0], b[0]-c[0], 0.]
    z = [p[1]+.5*fv.G*s*s for p, s in zip((a, b, c), t)]
    tm, zm = sum(t)/3, sum(z)/3
    v = sum((s-tm)*y for s, y in zip(t, z))/sum((s-tm)**2 for s in t)
    h = zm-tm*v
    if (v >= -.4 or h <= fv.CONTACT
            or max(abs(y-h-v*s) for y, s in zip(z, t)) > .006):
        return
    incoming = sqrt(v*v+2*fv.G*(h-fv.CONTACT))
    return c[0]+(incoming+v)/fv.G, incoming


def _turn(points, wrist):
    """Require a measured absolute rise and a compatible downward approach."""
    if len(points) < 5:
        return
    low, current = points[-2:]
    if (not .006 <= low[1] <= .075 or current[1]-low[1] < .006
            or min(p[1] for p in points[-4:-2]) < low[1]-.006
            or max(abs(low[2]), abs(current[2])) > .075):
        return
    for k in reversed(range(2, len(points)-2)):
        a, b, c = points[k-2:k+1]
        if (c[1] < .055 or low[0]-c[0] > .15 or a[1]-c[1] < .02
                or not a[1] > b[1] > c[1]):
            continue
        pair = _fit(a, b, c)
        if pair is None:
            continue
        crossing, incoming = pair
        dt = current[0]-crossing
        if (not 1. < incoming < 3. or abs(low[0]-crossing) > .055
                or not .005 < dt < .135):
            continue
        ratio = ((current[1]-fv.CONTACT)/dt+.5*fv.G*dt)/incoming
        if not .20 < ratio < 1.10:
            continue
        descending = [(t, y, r) for t, y, r in wrist if abs(t-crossing) <= .075 and
                      any(.018 < t-s <= .16 and y-p > .4*r for s, p, _ in wrist)]
        if descending:
            rose = any(.018 < s-t <= .13 and y-p > .24*r for t, y, r in descending
                       for s, p, _ in wrist)
            return Turn(crossing, incoming, ratio, rose)


class Observer:
    """One camera-only observer per stationary scene. No predeclared drop time."""

    def __init__(self):
        self.tracker = fv.Observer()
        self.side = deque(maxlen=10)
        self.wrist = deque(maxlen=12)
        self.blade = None
        self.last_wrist = -float("inf")

    def read(self, now, blade, frames):
        estimate = self.tracker.observe_frames(now, blade, frames)
        if blade is None or tuple(blade) != self.blade:
            self.blade = None if blade is None else tuple(blade)
            self.side.clear()
            self.wrist.clear()
        if blade is None:
            return estimate, None
        scale = .076/blade[2]
        for f in frames:
            if f.wrist is not None and f.wrist_stamp > self.last_wrist:
                self.last_wrist = f.wrist_stamp
                if not f.wrist_repeated:
                    self.wrist.append((f.wrist_stamp, *f.wrist[1:]))
        if (not frames or estimate.stamp != frames[-1].stamp
                or estimate.reason not in ("measured", "enlarged") or estimate.age > .095):
            return estimate, None
        f = frames[-1]
        if hypot(f.face[0]-blade[0], f.face[1]-blade[1])*scale > .005:
            self.side.clear()
            return estimate, None
        if self.side and not .010 <= f.stamp-self.side[-1][0] <= .100:
            self.side.clear()
        self.side.append((f.stamp, (blade[1]-f.ball[1])*scale, (f.ball[0]-blade[0])*scale))
        return estimate, _turn(list(self.side), self.wrist)


class Delay:
    """Comparison after four 30 Hz intervals from an earlier paired cue."""
    def __init__(self):
        self.due = None

    def read(self, estimate, paired):
        if self.due is None and paired:
            self.due = estimate.time+4/30
        return (self.due is not None and self.due-1.e-9 <= estimate.time <= self.due+.1
                and estimate.reason in ("measured", "enlarged") and estimate.age <= .095)
