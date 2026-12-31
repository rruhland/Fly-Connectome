"""CL2031. Scoring helpers only. No simulator setup or controller imports."""
from __future__ import annotations

import numpy as np


def common_heights(samples, court):
    """Maximum simultaneous rise and separation, per flight through expiry.

    Start from the physical hit row. Never continue after the next hit or loss.
    Use the same signed normal and origin as the moving disk contact.
    """
    a = np.asarray(samples).reshape(-1, 26)
    hits = np.flatnonzero(a[:, court.CLOSING] > 0.)
    out = []
    for at, stop in zip(hits, [*hits[1:], len(a)]):
        flight = a[at:stop]
        loss = np.flatnonzero(flight[:, court.LIVE] <= 0.)
        if len(loss):
            flight = flight[:loss[0]]
        rise = flight[:, court.BALL][:, 2] - a[at, court.BALL][2]
        normal = flight[:, court.NORMAL]
        gap = ((flight[:, court.BALL]-flight[:, court.FACE])*normal).sum(axis=1)-.026
        out.append([float(gap.max(initial=0.)), float(np.minimum(gap, rise).max(initial=0.))])
    return out


def streak(hits, heights, threshold):
    if len(heights) != len(hits):
        raise ValueError("Mismatched expiry")
    n = 0
    for h, (_, common) in zip(hits[1:], heights[1:]):
        if h[0] <= .05 or common < threshold:
            break
        n += 1
    return n


def rotate(rows):
    """Only permute completed and informative measurements, never future observations."""
    usable = [i for i, r in enumerate(rows) if r["reading"] is not None]
    if len(usable) < 2:
        return {}
    return dict(zip(usable, usable[1:]+usable[:1]))


def divergence(a, b):
    for i, (x, y) in enumerate(zip(a["command"], b["command"], strict=True)):
        if x != y:
            return i
    return None
