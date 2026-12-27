"""CL1655. One rate readout from a learned public stroke through recovery."""
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1655_return_curve')
MODES = ('coupled', 'detached')
LOCK = '823ce34b0beea59aa48927f5b21f0b824d272a0470a7d5354cc0bacaf28d29c7'


@lru_cache(maxsize=64)
def readout(t):
    """Map the first t+1 learned rates to joint rates with a common rest target."""
    if not 3 <= t <= 45:
        raise ValueError('invalid strike time')
    m, n = t+1, t+27
    diff = np.diff(np.pad(np.eye(n), ((2, 2), (0, 0))), n=2, axis=0)
    weight = np.where(np.arange(n) < m, 1., .1)
    gram = np.diag(weight) + 8.*(diff.T @ diff)
    constraints = np.array([np.arange(n) < h for h in (t-2, m, n)], float)
    lhs = np.block([[gram, constraints.T], [constraints, np.zeros((3, 3))]])
    rhs = np.vstack([np.eye(n, m), constraints[:2, :m], np.zeros((1, m))])
    transform = np.linalg.solve(lhs, rhs)[:n]
    transform.setflags(write=False)
    return transform


def movements(commands, t, ref, limits):
    """Keep the ordinary controller if either member of the contrast is infeasible."""
    learned = np.asarray(commands, float)
    if not 3 <= t < len(learned) or t > 45:
        return None, 'clock'
    step, lo, hi = np.asarray(limits)[:, :5]
    raw = readout(t) @ learned[:t+1]
    path = ref[:5] + step*np.cumsum(raw, axis=0)
    bounded = np.clip(path, lo, hi)
    excursion = abs(path-bounded).max(0)
    coupled = np.diff(np.vstack([ref[:5], bounded]), axis=0)/step
    detached = coupled.copy()
    detached[:t+1] = learned[:t+1]
    for n in (t-2, t+1):
        if np.max(abs(step*np.sum(coupled[:n]-learned[:n], axis=0))) > 1.e-10:
            return None, 'displacement'
    for u in (coupled, detached):
        if not np.isfinite(u).all() or np.max(abs(u)) > .8:
            return None, 'command'
        path = ref[:5] + step*np.cumsum(u, axis=0)
        if np.max(abs(path-np.clip(path, lo, hi))) > 1.e-10:
            return None, 'position'
        np.testing.assert_allclose(path[-1], ref[:5], atol=1.e-10, rtol=0.)
    return dict(coupled=coupled, detached=detached, excursion=excursion), None


def opening(player, motor):
    """Use the forecast and memory already available at the first public cue."""
    if player.entry['length'] <= 4:
        return None, None, 'revision'
    keys, codes, _ = player.acquired
    idx, weight = motor.address(keys, player.f)
    code = weight @ codes[idx]
    t = round(max(7., player.clock+code[10]))
    np.testing.assert_array_equal(motor.decode(code, player.clock, player.origin,
                                              player.bank.limits), player.commands)
    pair, why = movements(player.commands, t, player.origin, player.bank.limits)
    return pair, t, why
