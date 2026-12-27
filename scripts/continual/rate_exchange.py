"""CL1937. Offline local intervention on a learned command, with exact rejoin.

This diagnostic uses the original future commands. Never issue these changes.
"""
from itertools import product

import numpy as np

DIRECTIONS = np.array([d for d in product((-1, 0, 1), repeat=3) if any(d)], int)


def admissible(commands, start, origin, limits):
    """Reconstruct all bounds of the original capped drive, including braking."""
    u = np.asarray(commands)
    limits, origin = np.asarray(limits), np.asarray(origin)
    if (u.ndim != 3 or u.shape[-1] != 5 or limits.ndim != 2 or limits.shape[1] < 2
            or origin.shape != (3,) or start < 2 or start+len(limits) > u.shape[1]
            or not np.isfinite(limits[:, :2]).all() or not np.isfinite(origin).all()):
        raise ValueError("Need a finite drive history with two preceding reads")
    active = u[:, start-2:start+len(limits), 1:4] - origin
    current = active[:, 1:-1]
    speed = np.diff(active, axis=1)
    cap = np.where(limits[:, 1:2] > .120-1/30, 4., 8.)
    accel = limits[:, :1]

    def room(x):
        return np.minimum(x, np.floor((x+4)/2))

    lo = np.maximum(np.maximum(-cap, speed[:, :-1]-accel),
                    -room(34+current+np.minimum(origin, 0)))
    hi = np.minimum(np.minimum(cap, speed[:, :-1]+accel),
                    room(34-current-np.maximum(origin, 0)))
    return ((speed[:, 1:] >= lo) & (speed[:, 1:] <= hi)).all((1, 2))


def neighborhood(base, start, origin, limits):
    """Return unchanged tape followed by the full legal one-count neighborhood."""
    if not admissible(base[None], start, origin, limits)[0]:
        raise ValueError("Original command violates the capped drive bounds")
    indices = np.arange(max(0, len(limits)-2))+start
    times = np.repeat(indices, len(DIRECTIONS))
    shifts = np.tile(DIRECTIONS, (len(indices), 1))
    batch = np.repeat(base[None], 1+len(times), axis=0)
    batch[np.arange(1, len(batch)), times, 1:4] += shifts
    ok = admissible(batch, start, origin, limits)
    return batch[ok], np.r_[-1, times][ok], np.vstack(([0, 0, 0], shifts))[ok]


def intervene(x, u, start, times, body=None):
    """Force the changed position, restored position and restored velocity only.

    Optionally lock the body readout at the last common observation. Pairs use
    the same readout and intervention boundary for the unchanged control.
    """
    if len(times) != len(u) or np.any(times < start) or np.any(times+2 >= start+len(x)):
        raise ValueError("Three active writes are required for the exchange")
    seq = np.repeat(x[None], len(u), axis=0)
    if body is not None:
        z = np.clip((body[times]-.45)/.32, -1.5, 1.5)
        active = np.arange(len(x))[None, :] >= (times-start)[:, None]
        seq[:, :, 2::11] += active[:, :, None] * z[:, None, :] * seq[:, :, 3::11]
        seq[:, :, 3::11] *= ~active[:, :, None]
    i, k = np.arange(len(u))[:, None], times[:, None]+np.arange(3)
    block = np.zeros((len(u), 3, 33))
    block[:, :, ::11] = u[i, k, 1:4]-u[i, k-1, 1:4]
    block[:, :, 2::11] = 2.4
    block[:, :, 3::11] = -2.56
    seq[i, k-start, 2:] = block
    return seq


def gates(t, first, second, hit):
    return dict(anytime=t >= 0, after_first=t >= first, at_first=t == first,
                after_second=t >= second, at_second=t == second, after_hit=t >= hit)


def protected(low, high, motion):
    """Compare with row zero across clocks and both motion streams."""
    better = low[:, 6] > low[0, 6]
    saved = (low >= low[:1]).all(1) & (high >= high[:1]).all(1)
    robust = better & saved & (low.min(1) > low[0].min())
    quiet = np.ones(len(low), bool)
    for k in (0, 3):  # turns, speed, jerk per speed
        quiet &= motion[:, k] <= motion[0, k]
        quiet &= abs(motion[:, k+1]-motion[0, k+1]) <= .05*motion[0, k+1]+1e-10
        quiet &= motion[:, k+2] <= motion[0, k+2]+1e-9
    return robust, robust & quiet & (motion[:, -1] <= motion[0, -1]+1e-10)
