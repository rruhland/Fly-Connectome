"""CL1769. Infer joint timing from encoder motion during an ordinary approach."""
from pathlib import Path

import numpy as np

from . import intercept_memory, joint_pace

ROOT = Path('artifacts/cl1769_broad_table')
LOCK = '90d829a4cea59c7219381260eaa1efc8e2901926ff1bf0309e586639790e6e51'
ROLES = ('carry', 'frozen', 'one', 'two', 'prefix', 'reset', 'previous', 'pooled',
         'rotate', 'raw')
MAX_READS = 8
AGES = np.arange(4)
COUNT = 2*np.pi/4096


def features(q):
    """Each row ends at a completed read. No movement across episode boundaries."""
    q = np.asarray(q)
    if q.ndim != 2 or q.shape[1] != 5 or not 2 <= len(q) <= MAX_READS+1:
        raise ValueError('Need one initial encoder vector and one to eight further reads')
    rounded = COUNT*np.rint(q/COUNT)
    change = np.diff(rounded, axis=0)
    previous = np.vstack((np.zeros(5), change[:-1]))
    return np.column_stack((rounded[1:]-rounded[0], change, previous))


def fit(examples):
    """Practice examples are observed angles and the successive public references."""
    gram = 1.e-4*np.eye(15)
    cross = np.zeros((15, 5))
    count = 0
    for q, ref in examples:
        if np.shape(q) != np.shape(ref):
            raise ValueError('Each encoder read needs a reference')
        x = features(q)
        target = np.asarray(ref)[1:]-ref[0]
        gram += x.T@x
        cross += x.T@target
        count += len(x)
    if count == 0:
        raise ValueError('Empty practice')
    return np.linalg.solve(gram, cross), count


def evidence(displacement, increments):
    """Compare inferred movement of the reference to delayed issued increments."""
    if np.shape(increments) != np.shape(displacement) or len(increments) == 0:
        raise ValueError('Missing completed interval')
    requested = np.vstack((np.zeros(5), np.cumsum(increments, axis=0)))
    idx = np.maximum(0, np.arange(1, len(requested))[:, None]-AGES[None])
    error = (requested[idx]-np.asarray(displacement)[:, None])/.006
    return -.5*np.sum(error**2, axis=0).T


def posterior(loglike, previous=None):
    offsets = loglike-loglike.max(axis=1, keepdims=True)
    weights = np.exp(offsets)
    if previous is not None:
        weights *= .90*previous+.10/len(AGES)
    return weights/weights.sum(axis=1, keepdims=True)


class Observer:
    """Retain only four probabilities per joint. The inverse stays fixed."""

    def __init__(self, inverse, role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.inverse = inverse
        self.prob = None

    def begin(self):
        if self.role == 'reset':
            self.prob = None

    def choose(self, q, increments):
        x = features(q)
        if self.role in ('frozen', 'one', 'two'):
            return np.full(5, ('frozen', 'one', 'two').index(self.role))
        estimated = x[:, :5] if self.role == 'raw' else x@self.inverse
        likelihood = evidence(estimated, increments)
        if self.role == 'pooled':
            likelihood = likelihood.sum(axis=0, keepdims=True)
        prev = None if self.role == 'prefix' else self.prob
        self.prob = posterior(likelihood, prev)
        if self.role == 'previous':
            return np.zeros(5, dtype=int) if prev is None else prev.argmax(axis=1)
        best = self.prob.argmax(axis=1)
        if self.role == 'pooled':
            return np.repeat(best, 5)
        return np.roll(best, 2) if self.role == 'rotate' else best


def join(bank, f, origin, ref, velocity, limits, ages):
    """Same integrated target, per-axis arrival clock. Use only issued references."""
    idx, weights = intercept_memory.address(bank[0], f)
    code = weights@bank[1][idx]
    out = np.empty((46, 5))
    for age in np.unique(ages):
        columns = ages == age
        move = joint_pace.finish(code, 60*f[2]-age, origin, ref, velocity, limits)
        out[:, columns] = move[:, columns]
    return out


def ending(bank, f, origin, ref, velocity, limits, ages, revision):
    action = join(bank, f, origin, ref, velocity, limits, ages)
    if revision['length'] <= 4 and revision['changed']:
        # Recorded revision is available four reads after the cue.
        new_f = f+revision['gain']*(revision['weight']*np.asarray(revision['delta']))
        more = join(bank, new_f, origin, ref, velocity, limits, ages)
        more[4:8] += (more[:4]-action[:4]).mean(axis=0)
        action[4:] = np.clip(more[4:], -.8, .8)
    return action
