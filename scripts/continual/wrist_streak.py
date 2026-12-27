"""CL1788. Passive wrist-frame prediction using only delivered measurements."""
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby
from math import dist

import numpy as np


@dataclass(frozen=True)
class Frame:
    stamp: float             # Side stamp
    read: float              # Host batch
    visible: bool            # Only used after the batch
    wrist: float | None      # Delivered wrist stamp, even on missed detections
    mark: tuple | None       # Wrist center and radius
    encoder: tuple           # Measured shoulder, elbow and pitch in degrees


class Memory:
    """Unit-regularized least squares for 2D prediction residuals."""
    def __init__(self, arm=True):
        self.arm = arm
        n = 11 if arm else 5
        self.gram = np.eye(n)
        self.rhs = np.zeros((n, 2))
        self.lessons = 0

    def learn(self, x, y):
        z = x[:len(self.gram)]
        self.gram += np.outer(z, z)
        self.rhs += np.outer(z, y)
        self.lessons += 1

    def residual(self, x):
        return x[:len(self.gram)] @ np.linalg.solve(self.gram, self.rhs)


def forecast(a, b, wrist, encoder, pause):
    """Advance the previous chord to the wrist stamp. Down is positive."""
    dt = b.wrist - a.wrist
    horizon = wrist - b.wrist
    ratio = horizon / dt
    radius = pause[2]
    start = np.asarray(b.mark[:2])
    delta = ratio * (start - a.mark[:2]) / radius
    gravity = .5 * 9.81 * horizon * (dt + horizon) / .020
    origin = (start - pause[:2]) / radius
    change = np.subtract(encoder, b.encoder)
    curvature = change - ratio * np.subtract(b.encoder, a.encoder)
    x = np.r_[delta, gravity, origin, change, curvature]
    straight = start + radius * delta
    return straight, straight + np.array([0., radius * gravity]), x


def eligibility(frame, anchor, seen, marks, pause):
    if frame.wrist is None:
        return 'absent'
    if frame.wrist in seen:
        return 'reused'
    if frame.read-frame.wrist > .050 or abs(frame.stamp-frame.wrist) > .040:
        return 'skew'
    if anchor is None or frame.read-anchor > .120:
        return 'anchor'
    if frame.wrist <= anchor:
        return 'older'
    if len(marks) < 2 or pause is None:
        return 'calibration'
    a, b = marks[-2:]
    if not (.012 <= b.wrist-a.wrist <= .085 and .012 <= frame.wrist-b.wrist <= .085):
        return 'interval'
    if b.mark[1]-a.mark[1] < .4*pause[2]:
        return 'prior_direction'
    return 'ready'


def check(row, mark, extent):
    """Compare one delivered mark with a preexisting forecast. Returns no action."""
    measured = mark is not None
    eligible = row['state'] == 'ready'
    radius = row['radius']
    descending = bool(measured and eligible and mark[1]-row['last_y'] >= .4*radius)
    length = extent/radius if measured and extent is not None and radius else None
    streak = bool(descending and length is not None and length >= 1.1)
    errors = {k: dist(p, mark[:2])/radius for k, p in row['points'].items()} if measured else {}
    center = [k for k, error in errors.items() if descending and error <= .5]
    return dict(measured=measured, descent=descending, length=length, streak=streak,
                error=errors, center=center, both=center if streak else [])


def validate(frame, previous):
    if not np.isfinite([frame.read, frame.stamp, *frame.encoder]).all() or len(frame.encoder) != 3:
        raise ValueError('Invalid measurement')
    if frame.stamp > frame.read or (previous and
            (frame.read < previous.read or frame.stamp <= previous.stamp)):
        raise ValueError('Unordered or future side observation')
    if frame.wrist is not None and not -np.inf < frame.wrist <= frame.read:
        raise ValueError('Future wrist observation')
    if frame.mark is not None and (frame.wrist is None or len(frame.mark) != 3 or
            not np.isfinite(frame.mark).all() or frame.mark[2] <= 0):
        raise ValueError('Invalid wrist mark')


def observe(frames, models):
    """One clip. A read's entire forecast set precedes all labels from that read."""
    last = anchor = pause = None
    seen, marks, out = {}, [], []
    count = 0
    for _, items in groupby(frames, key=lambda f: f.read):
        batch = list(items)
        pending = []
        for f in batch:
            validate(f, last)
            last = f
            if f.wrist is not None and f.wrist in seen and seen[f.wrist] != f.mark:
                raise ValueError('Changed repeated wrist mark')
            if f.wrist is not None and seen and f.wrist < max(seen):
                raise ValueError('Out of order wrist packet')
            state = eligibility(f, anchor, seen, marks, pause)
            r = float(pause[2]) if pause is not None else None
            row = dict(at=f.stamp, read=f.read, wrist=f.wrist, anchor=anchor, radius=r,
                       state=state, points={}, last_y=None,
                       lessons={k: m.lessons for k, m in models.items()})
            if state == 'ready':
                a, b = marks[-2:]
                row['last_y'] = b.mark[1]
                line, gravity, x = forecast(a, b, f.wrist, f.encoder, pause)
                row['points'].update(velocity=line.tolist(), gravity=gravity.tolist())
                for k, model in models.items():
                    row['points'][k] = (gravity + r * model.residual(x)).tolist()
                pending.append((f, b, gravity, x, r))
            out.append(row)
            # Reserve the timestamp now, not the mark as a teacher or predictor.
            if f.wrist is not None:
                seen[f.wrist] = f.mark
        for f, b, gravity, x, r in pending:
            if (f.mark and f.mark[1]-b.mark[1] >= .4*r and
                    abs(b.mark[1]-pause[1]) <= 8*r):
                target = (np.asarray(f.mark[:2])-gravity)/r
                for k, model in models.items():
                    if k not in ('fixed', 'between'):
                        model.learn(x, target)
        for f in batch:
            if f.visible:
                anchor = f.stamp
            if f.mark and (not marks or marks[-1].wrist != f.wrist):
                marks.append(f)
            count += 1
            if count == 12 and len(marks) >= 4:
                pause = np.median([p.mark for p in marks], axis=0)
    return out


class Session:
    """Carry learned coefficients and precision across offers, no setup features."""
    def __init__(self, practice):
        self.models = dict(fixed=deepcopy(practice['carry']), cold=Memory(), **deepcopy(practice))

    def offer(self, frames):
        self.models['reset'] = deepcopy(self.models['fixed'])
        self.models['between'] = deepcopy(self.models['carry'])
        return observe(frames, self.models)
