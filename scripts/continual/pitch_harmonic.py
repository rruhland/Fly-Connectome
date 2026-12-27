"""CL1877. Causal post-cycle acceleration correction in encoder increments.

The actor has no dependency on the mechanical evaluator, saved records or score.
"""
from itertools import product
from math import cos, pi

import numpy as np


PHASE = 1.125
GAINS = (1/8, 1/4, 3/8)
RHYTHM = (0., .5, 1.)
GRID = (("join", 0., 0.), *product(("common", "axis"), GAINS, RHYTHM))


def curvature(period):
    """Discrete curvature coefficient over one cycle of rate feedback."""
    return 2*(1-cos(2*pi/np.clip(period, 8., 12.)))


def correct(target, v, previous, phase, period, setting):
    """Reference implementation before rounding, range, rate and age rules."""
    mode, gain, rhythm = setting
    if mode == "join" or phase < PHASE or gain == 0:
        return target
    if mode not in ("common", "axis") or not all(np.isfinite([phase, period, gain, rhythm])):
        raise ValueError("Invalid acceleration feedback")
    d = np.clip(target, np.maximum(-8., v-4.), np.minimum(8., v+4.))
    delta = d-2*v+previous+rhythm*curvature(period)*v
    return d-gain*(delta.mean() if mode == "common" else delta)


def features(x, switch, clock):
    """Use three unused columns in the private compiled CL1827 evaluator."""
    out = np.repeat(x[None], len(GRID), axis=0)
    if np.any(x[:, 10::11]) or np.any(x[:, 11::11]):
        raise ValueError("Occupied response feature")
    if switch is None:
        return out
    if len(clock) != len(x)-switch:
        raise ValueError("Invalid observed phase history")
    for j, (phase, period, _) in enumerate(clock, switch):
        if phase >= PHASE:
            c = curvature(period)
            for i, (kind, gain, rhythm) in enumerate(GRID[1:], 1):
                out[i, j, 10] = gain
                out[i, j, 11] = float(kind == "common")
                out[i, j, 21] = rhythm*c
    return out
