"""CL1599. Anticipate two signed displacements around a future extremum.

An optional center-time comparison uses one more reading. This module consumes
only recorded time, measured pitch positions, requested pitch angles and breaks
between movements. It produces distributions in encoder counts, never actions.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .cross_axis import STEP


def features(u, q, change, command):
    """One unit direction and scale per joint. The constant prevents division by zero."""
    x = np.column_stack((change, u-q, command, np.full(3, 2.)))
    scale = np.linalg.norm(x, axis=1)
    return x, scale


@dataclass
class Frame:
    number: int
    read: int
    stamp: float
    x: np.ndarray
    scale: np.ndarray
    known: np.ndarray


@dataclass
class Outcome:
    frame: Frame
    future: np.ndarray


def predict(frame, completed, axis, *, kind='shape', exclude=(), shift=0):
    """Match no more than one trajectory per earlier or current movement."""
    current = frame.x[axis].copy()
    current[0] += shift
    current[3] -= shift
    scale = np.linalg.norm(current)
    known = np.array([frame.known[axis]+shift, 0.])
    nearest = {}
    for example in completed:
        past = example.frame
        if past.number in exclude:
            continue
        if kind == 'clock':
            distance = ((frame.stamp-past.stamp)*.03)**2
        elif kind == 'raw':
            diff = current - past.x[axis]
            distance = diff @ diff
        else:
            diff = current/scale - past.x[axis]/past.scale[axis]
            distance = diff @ diff
        if past.number not in nearest or distance < nearest[past.number][0]:
            nearest[past.number] = (distance, example)
    if not nearest:
        return known[None], np.ones(1), []
    selected = sorted(nearest.values(), key=lambda x: x[0])[:3]
    floor = {'clock': 1., 'raw': 2.}.get(kind, .1)
    w = np.array([1/(distance+floor**2) for distance, _ in selected])
    draws, donors = [], []
    for distance, example in selected:
        source = example.frame
        ratio = 1. if kind in ('clock', 'raw') else scale/source.scale[axis]
        future = example.future[axis] * ratio
        draws.append(known + (-future if kind == 'reverse' else future))
        donors.append([source.number, source.read, float(distance), float(ratio)])
    return np.array(draws), w/w.sum(), donors


class History:
    """Commit a motion segment only when its last endpoint has arrived."""

    def __init__(self, center=False, integer=True):
        self.center = center
        self.integer = integer
        self.completed = []
        self.number = -1

    def start(self):
        self.number += 1
        self.read = -1
        self.pending = deque()
        self.u = self.q = np.zeros(3)
        self.du = np.zeros((3, 3))
        self.dq = np.zeros((3, 3))
        self.stamp = None

    def tick(self, stamp, command, reading):
        if self.number < 0:
            raise ValueError('Start a movement first')
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError('Nonincreasing read stamps')
        pair = np.asarray((command, reading), float)/STEP
        if pair.shape != (2, 3) or not np.isfinite(pair).all() or not np.isfinite(stamp):
            raise ValueError('Need a time and two pitch triples')
        u, q = np.rint(pair) if self.integer else pair
        self.read += 1
        self.stamp = stamp
        self.du[:, 1:] = self.du[:, :-1].copy()
        self.dq[:, 1:] = self.dq[:, :-1].copy()
        self.du[:, 0], self.dq[:, 0] = u-self.u, q-self.q
        self.u, self.q = u, q
        horizon = 2 if self.center else 3
        if self.pending and self.read - self.pending[0].read == horizon:
            first = self.pending.popleft()
            # The last two intervals are after the candidate extremum.
            after = self.dq[:, :2].sum(axis=1)
            before = np.zeros(3) if self.center else self.dq[:, 2]
            self.completed.append(Outcome(first, np.column_stack([before, after])))
        if self.read < (2 if self.center else 1):
            return None
        x, scale = features(u, q, self.dq, self.du)
        known = self.dq[:, :2 if self.center else 1].sum(axis=1)
        frame = Frame(self.number, self.read, stamp, x, scale, known)
        self.pending.append(frame)
        return frame


def alerts(draws):
    rounded = np.rint(draws)
    return (rounded[:, 0]*rounded[:, 1] < 0) & (abs(rounded).min(axis=1) >= 3)


def grade(draws, weight, target):
    """Weighted energy score for a bivariate outcome, event risk and mean."""
    diff = np.linalg.norm(draws-target, axis=1)
    pair = np.linalg.norm(draws[:, None, :]-draws[None, :, :], axis=2)
    score = weight @ diff - .5 * weight @ pair @ weight
    return dict(energy=float(score), risk=float(weight @ alerts(draws)),
                estimate=(weight @ draws).tolist())
