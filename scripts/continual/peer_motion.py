"""CL1657. Estimate abrupt reversal risk from lagging or opposing pitch motion."""
from __future__ import annotations

import numpy as np

from .servo_distribution import Distribution, STEP

PHASES = ("together", "opposed", "newly_quiet", "quiet")
ROLES = ("carry", "delay", "command", "frozen", "cold", "reset")


def counts(v):
    """The Desk releases contain angles rounded to .01 degree."""
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Need three finite angles")
    return np.rint(a / STEP).astype(int)


def phase(axis, direction, current, previous):
    """Classify the two other joints in counts, relative to one incoming step."""
    if axis not in range(3) or not direction:
        raise ValueError("Need a valid axis moving in a known direction")
    direction = 1 if direction > 0 else -1
    peers = [j for j in range(3) if j != axis]
    if any(direction * current[j] >= 2 for j in peers):
        return 0
    if any(direction * current[j] <= -2 for j in peers):
        return 1
    if any(abs(previous[j]) >= 2 for j in peers):
        return 2
    return 3


class Evidence:
    """Two categorical distributions smoothed with one count per class and bin."""

    def __init__(self):
        self.hist = np.ones((2, len(PHASES)), int)

    def learn(self, index, event):
        self.hist[int(event), index] += 1

    def reweight(self, probability, index):
        no, yes = self.hist[:, index] / self.hist.sum(axis=1)
        return float(probability * yes / (probability * yes + (1 - probability) * no))


class Observer:
    """Passive read-before-update observer. Angles are relative to activation in degrees."""

    def __init__(self):
        self.base = Distribution()
        self.models = {role: Evidence() for role in ROLES}
        self.begin()

    def begin(self):
        """Discard incomplete labels, never join movements across a gap."""
        self.base.reset()
        self.models["reset"] = Evidence()
        self.last = self.command = None
        self.old = self.older = self.du = np.zeros(3, int)
        self.pending = []
        self.index = 0

    def tick(self, u, q, *, practice):
        """Return completed predictions for grading, then expose new ones in pending."""
        target, measured = counts(u), counts(q)
        first = self.last is None
        v = np.zeros(3, int) if first else measured - self.last
        du = target if first else target - self.command
        completed = []
        for old in self.pending:
            j = old["axis"]
            event = bool(abs(v[j]) >= 2 and v[j] * old["incoming"] < 0)
            completed.append(dict(old, actual=int(v[j]), event=event))
            for role, model in self.models.items():
                if (role == "frozen" and not practice) or (role == "cold" and practice):
                    continue
                model.learn(old["index"].get(role, old["index"]["carry"]), event)

        result = self.base.tick(u, q)
        self.pending = []
        for j in np.flatnonzero(abs(v) >= 2).tolist():
            risk = float(result["local"][3, j])
            index = dict(carry=phase(j, v[j], v, self.old),
                         delay=phase(j, v[j], self.old, self.older),
                         command=phase(j, v[j], du, self.du))
            predictions = {r: m.reweight(risk, index.get(r, index["carry"]))
                           for r, m in self.models.items()}
            self.pending.append(dict(read=self.index, axis=j, incoming=int(v[j]),
                                     held=bool(not du.any()), index=index,
                                     risk=dict(base=risk, **predictions)))
        self.last, self.command = measured, target
        self.older, self.old, self.du = self.old, v, du
        self.index += 1
        return completed
