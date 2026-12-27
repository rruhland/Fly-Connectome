"""CL1877 exploratory variant. Reassess pitch effort from recent public ascent."""
from itertools import product

import numpy as np

from .pitch_harmonic import PHASE


THRESHOLDS = (1.5, 2., 2.5, 3., 3.5)
PEAKS = (1/4, 1/2, 3/4)
GRID = (("join", 0., 0.), *product(("observed", "ignore", "reverse", "early"), THRESHOLDS, PEAKS))


def recent(samples, sign=1):
    return any(m and sign*m["vz"] > .25 for m in samples)


def weight(kind, threshold, peak, age, clear):
    if kind == "join" or (kind != "ignore" and clear):
        return 0.
    return peak * min(1., max(0., age-threshold+int(kind=="early")))


def control(target, last, w):
    if not w:
        return target
    feasible = np.clip(target, np.maximum(-8., last-4.), np.minimum(8., last+4.))
    return feasible+w*(.5*last-feasible)


def schedule(frames, switch, clock):
    h = np.zeros((len(GRID), len(frames)))
    if switch is None:
        return h
    up = down = -3
    for i, f in enumerate(frames):
        obs = f["obs"]
        if recent(obs["samples"]):
            up = i
        if recent(obs["samples"], -1):
            down = i
        if i < switch or clock[i-switch, 0] < PHASE:
            continue
        ask = f["effect"]["request"]
        if ask is None:
            continue
        overdue = 30*(obs["now"]+.5-ask["time"])
        for z, (kind, threshold, peak) in enumerate(GRID[1:], 1):
            clear = i - (down if kind=="reverse" else up) < 3
            h[z, i] = weight(kind, threshold, peak, overdue, clear)
    return h
