"""CL1820. Public descent clock, feedback coefficients and completed optical lessons."""
from dataclasses import dataclass
from statistics import median

import numpy as np

from .arc_crossing import intersect

CENTERS = (2., 0., -2., -4.5, -7., -9.5, -12., -15., -18.)
SHAPE = (len(CENTERS), 3, 7)
STEP = 360./4096.
ROLES = ("reset", "carry", "reverse", "always", "recent")


def design(h, speed, origin, side):
    """CL1608 linear coefficients. Each side value is available at that read."""
    side = np.asarray(side)
    # Undo the original .55 rebound extrapolation, then use descent time units.
    lead = (h-33.*speed/9.81-np.arange(len(side)))/np.clip(speed/2.05, .85, 1.15)
    b = np.exp(-.5*((lead[:, None]-CENTERS)/1.40)**2)
    b /= np.maximum(1., b.sum(1, keepdims=True))
    return b, (speed-2.05)/.30, np.mean(origin)/14., side


def rates(ordinary, features, w):
    """Replace the active raw rate. Retain the ordinary clock limits and visual stop."""
    b, speed, pos, side = features
    if w.shape[1:] != SHAPE or ordinary.shape != (len(side), 35):
        raise ValueError("Invalid feedback dimensions")
    z = np.broadcast_to(ordinary, (len(w), *ordinary.shape)).copy()
    if len(side):
        y = (b@w.reshape(len(w), len(CENTERS), 21)).reshape(len(w), len(side), 3, 7)
        z[:, :, 2:] = 0.
        z[:, :, 2::11] = y[..., 0]+speed*y[..., 1]+pos*y[..., 2]+side[None, :, None]*y[..., 3]
        for k in range(3):
            z[:, :, k+3::11] = y[..., 4+k]
    return z


def observe(detections):
    """Measure relative speed on either side of an apparent low, after the offer."""
    held, marks = [], []
    for d in detections:
        ball, face, gate = d["ball"], d["face"], d["gate"]
        if not ball or not face:
            if len(held) < 5:
                held.clear()
            continue
        if not gate["verified"] and len(held) < 5:
            held.append(float(ball[2]))
        marks.append((gate["stamp"]*1000., -float(ball[1]), -float(face[1]), gate["verified"]))
    if len(held) < 5 or median(held) <= 0 or not marks:
        return None
    t, ball, face, ok = np.asarray(marks).T
    if not np.isfinite([t, ball, face]).all() or np.any(np.diff(t) <= 0):
        return None
    gap = (ball-face)/median(held)
    k = next((j for j in range(1, len(marks)-1)
              if ok[j] and gap[j] < min(gap[j-1], gap[j+1], 3.8)), None)
    if k is None:
        return None
    scale = 20./median(held)
    dt = t-t[k]
    use = abs(dt) <= 148
    arc = intersect(dt[use], scale*ball[use])
    if arc is None:
        return None
    near = abs(dt-arc["offset_ms"]) <= 56
    if near.sum() < 2:
        return None
    x = dt[near]-np.mean(dt[near])
    blade = float(scale*(x@face[near])/(x@x))
    approach = blade-arc["approach"]
    outgoing = arc["departure"]-blade
    if approach <= 0 or outgoing <= 0:
        return None
    return dict(ratio=outgoing/approach, blade=blade, arc=arc, stamp=t[k]+arc["offset_ms"])


def key(body, origin):
    a = np.asarray([body, origin], float)
    if a.shape != (2, 3) or not np.isfinite(a).all():
        raise ValueError("Expected finite preparation of three axes")
    return a/np.array([[.10], [5.]])


@dataclass
class Memory:
    trials: list

    def add(self, body, origin, evidence):
        self.trials.append((key(body, origin), evidence))

    def choose(self, body, origin, role):
        if role not in ROLES:
            raise ValueError(role)
        here = key(body, origin)
        if role in ("always", "reset"):
            return role == "always", None
        for j in reversed(range(len(self.trials))):
            old, lesson = self.trials[j]
            if lesson is None:
                continue
            if role == "recent" or np.max(np.mean((here-old)**2, axis=1)) <= 1.:
                return bool((lesson["ratio"] < .69) ^ (role == "reverse")), j
        return False, None
