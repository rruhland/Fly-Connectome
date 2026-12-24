"""CL908. One public query retrieves a smooth sequence of five joint rates."""
import numpy as np

from .motion_attention import align
from .free_intercept import ramp

ROLES = ('integrated', 'aligned', 'sparse', 'broken')
SCALE = np.array([.09, .07, .14, 1., 1., 1.])


def address(keys, query):
    delta = (keys-query)/SCALE
    cost = np.sum(delta**2, axis=1)
    idx = np.argsort(cost, kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2, cost[idx[7]]*.5))
    basis = np.column_stack((np.ones(len(idx)), delta[idx]))
    gram = basis.T@(w[:, None]*basis) + np.diag([0.]+[.08]*6)
    w *= basis@np.linalg.solve(gram, np.eye(7)[0])
    return idx, w/w.sum()


def decode(code, clock, ref, limits):
    t = max(7., clock+code[10])
    step, lo, hi = limits[:, :5]
    v = code[5:10]
    u = (code[:5]-4.*v)/(t-4.5)
    k = np.arange(47)
    mix = ramp(k-t+6., 4.)
    path = (ref[:5] + (ramp(k, 1.)-mix)[:, None]*u
            + (mix-ramp(k-t-1., 4.))[:, None]*v)
    return np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)


def read(bank, f, ref, limits, role='integrated'):
    keys, codes, actions = bank
    if role not in ROLES:
        raise ValueError(role)
    if role == 'sparse':
        keys, codes = keys[::8], codes[::8]
    idx, w = address(keys, f)
    if role == 'aligned':
        u = align(actions[idx], keys[idx, 2], f[2])
        return np.clip(np.einsum('i,ijk->jk', w, u), -.8, .8)
    if role == 'broken':
        idx = (idx+len(keys)//2) % len(keys)
    return decode(w@codes[idx], f[2]*60., ref, limits)
