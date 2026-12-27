"""CL1724. Learn the resting face angle from public records between offers."""
from dataclasses import dataclass, field
from math import atan, degrees
from statistics import median

import numpy as np

from . import fall_vertical


@dataclass(frozen=True)
class Rest:
    raw: float
    applied: float
    wrist: tuple
    paired: tuple
    prior: float
    pitch: float
    issued: float
    read: float


def measure(wrist, prior, raw, applied, ticks, images):
    """Ten initial reads. No use of subsequent detections, grants or state."""
    if len(ticks) != 10 or len(wrist) != 6 or any(t['started'] for t in ticks):
        raise ValueError("Need ten stationary reads and a wrist appearance")
    t = ticks[-1]
    read = t['obs']['now']
    a = np.sqrt(np.linalg.eigvalsh(raw['shape']))
    static = [*wrist, raw['angle'], *raw['center'], a[0]/a[1], a[1]]
    pairs = []
    for d in images:
        g, w, b, f = d['gate'], d['wrist'], d['ball'], d['face']
        if g['stamp'] > g['read'] or g['read'] > read or w and w['stamp'] > read:
            raise ValueError("Measurement not delivered")
        if not (w and w['ball'] and b and f):
            continue
        x, y, r = w['ball']
        pairs.append(((b[0]-f[0])/b[2], (f[1]-b[1])/b[2],
                      (x-wrist[2])/r, (y-wrist[3])/r, r/b[2]))
        if len(pairs) == 5:
            break
    paired = (*static, *map(median, zip(*pairs))) if pairs else ()
    return Rest(raw['angle'], applied, tuple(wrist), paired, prior, sum(t['encoder']),
                sum(t['issued'][1:4]), read)


def flights(images):
    """Isolate the visible descent and following arc, skipping both low frames."""
    marks = []
    for i, d in enumerate(images):
        gate = d['gate']
        if gate['stamp'] > gate['read'] or marks and marks[-1][1] >= gate['stamp']:
            raise ValueError("Invalid camera stamp")
        if d['ball'] and d['face']:
            marks.append((i, gate['stamp'], *d['ball'], d['face'][1]))
    if len(marks) < 10:
        return
    held = marks[:5]
    y, r, face = map(median, zip(*(m[3:] for m in held)))
    if r <= 0 or face-y < 4*r or max(np.ptp(np.array(held)[:, 2:4], axis=0)) > .18*r:
        return
    start = next((i for i, m in enumerate(marks) if m[3] > y+.14*r), None)
    if start is None or start < 5:
        return
    lows = [i for i in range(start, len(marks)-1)
            if marks[i][3] > max(marks[i-1][3], marks[i+1][3], y+.5*(face-y))]
    if lows:
        yield marks[start-1:lows[0]], r
    if len(lows) > 1:
        yield marks[lows[0]+1:lows[1]], r


def component(segment, radius, even):
    if len(segment) < 5:
        return None
    slot, stamp, x, y, _, _ = np.array(segment).T
    if max(np.diff(stamp)) > .085:
        return None
    t = slot*.03328 if even else stamp
    t = t-t.mean()
    # Remove independent horizontal and vertical intercepts and velocities.
    def residual(observation):
        return observation-observation.mean()-t*((t@observation)/(t@t))
    u, v, s = map(residual, (x, y, t*t))
    den = v@v
    if den < len(v)*(.12*radius)**2:
        return None
    acceleration = .04 * (v@s)/(s@s)/radius
    k = (u@v)/den
    error = np.sqrt(np.mean((u-k*v)**2))/radius
    if not (4. < acceleration < 17. and abs(k) < .28 and error < .08):
        return None
    return float(k*den), float(den)


def gravity(images, even=False):
    parts = [p for segment, r in flights(images) if (p := component(segment, r, even))]
    if not parts:
        return None
    num, den = map(sum, zip(*parts))
    return -degrees(atan(num/den))


def fit(pairs, key):
    """Input pairs comprise public static records and practice teacher angles only."""
    x, y = zip(*[(getattr(r, key), label-r.prior-r.pitch) for r, label in pairs
                 if getattr(r, key)])
    x, y = np.array(x), np.array(y)
    center, scale = x.mean(0), x.std(0).clip(min=1.e-6)
    z = (x-center)/scale
    w = np.linalg.solve(z.T@z+.25*len(z)*np.eye(z.shape[1]), z.T@(y-y.mean()))
    return dict(key=key, n=len(x), center=center.tolist(), scale=scale.tolist(),
                w=w.tolist(), bias=float(y.mean()))


def predict(r, model):
    x = getattr(r, model['key'])
    if not x:
        return r.prior+r.pitch
    z = (np.array(x)-model['center'])/model['scale']
    return float(r.prior+r.pitch+model['bias']+z@model['w'])


@dataclass
class Memory:
    refs: list = field(default_factory=list)
    grips: list = field(default_factory=list)
    even: list = field(default_factory=list)
    falls: list = field(default_factory=list)

    def read(self, r):
        start = r.prior+r.pitch
        current = r.raw-median(self.refs) if self.refs else start
        return dict(zero=0., issued=r.prior+r.issued, installed=start, pooled=current,
                    frozen=r.raw-self.refs[0] if self.refs else start,
                    reversed=-current, grip=r.pitch+median(self.grips) if self.grips else start,
                    even=r.raw-median(self.even) if self.even else start,
                    fall=r.raw-median(self.falls) if self.falls else start)

    def finish(self, r, images):
        """Consume a complete earlier record. Never feeds its own prediction."""
        residual = gravity(images)
        even = gravity(images, True)
        old = fall_vertical.slope(images)
        if residual is not None:
            self.refs.append(r.applied+residual)
            self.grips.append(r.raw-r.applied-residual-r.pitch)
        if even is not None:
            self.even.append(r.applied+even)
        if old:
            self.falls.append(r.applied+old['angle'])
        return dict(curve=residual, equal=even, fall=old and old['angle'])
