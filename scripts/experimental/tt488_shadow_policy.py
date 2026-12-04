"""TT487's unchanged instantaneous target residual, with carried shadow labels.

Only the bank changes. Public state and its learned base field, local affine
rule, 60 neighbors, regularization and actuator interpretation stay fixed.
"""
from functools import lru_cache
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from .tt487_teacher_residual import Observation

ROOT = Path('artifacts/tt488_shadow_dagger')


@lru_cache(maxsize=5)
def bank(path):
    with np.load(path) as z:
        keys = z['keys'].astype(float)
        return cKDTree(keys), keys, z['targets'].astype(float)


class Player:
    def __init__(self, path):
        self.path = None if path is None else str(path)
        if self.path is not None:
            self.tree, self.keys, self.targets = bank(self.path)
        self.reset()

    def reset(self):
        self.observed = Observation()
        self.cpu, self.calls = 0., 0
        self.last_base = self.last_key = None

    def adjustment(self, key):
        dist, near = self.tree.query(key, k=60, eps=.05)
        delta = self.targets[near]
        if not np.any(delta):return np.zeros(5)
        if dist[0] < 1.e-5:return delta[0]
        offset = self.keys[near]-key
        weight = 1./np.maximum(dist, .05)**2
        weight /= weight.sum()
        center = weight@offset
        mean = weight@delta
        z = offset-center
        gram = z.T@(weight[:, None]*z)
        gram.flat[::len(gram)+1] += .035
        tangent = np.linalg.solve(gram, z.T@(weight[:, None]*(delta-mean)))
        return np.clip(mean-center@tangent, delta.min(0), delta.max(0))

    def command(self, x, q, ref, stride, lo, hi):
        start = process_time()
        base = self.observed.base(x, q).copy()
        target = base.copy()
        self.last_base = base.copy()
        if self.path is not None:
            self.last_key = self.observed.key(x, q, ref, base)
            target[:5] += self.adjustment(self.last_key)
        result = np.clip((np.clip(target, lo, hi)-ref)/stride, -.8, .8)
        self.cpu += process_time()-start
        self.calls += 1
        return result
