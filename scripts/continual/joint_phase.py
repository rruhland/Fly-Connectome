"""CL1636. Share a motor response and separate arm effects from incoming-ball effects.

The public interface takes only count increments, rounded readings and two optical
fields. Practice has matched arms for every arrival. The readout needs one arm.
"""
from itertools import product

import numpy as np


OFFSETS = tuple(product((0, -1, 1), repeat=3))
TAPS = 10
NEUTRAL = np.array([0., .25, .5, .25, 0., 0., 0., 0., 0., 0.])


def increments(du, q):
    """Pair writes with their next read. Never join the end of one stroke to another."""
    du, q = np.asarray(du, float), np.asarray(q, float)
    if (du.ndim != 2 or du.shape[1] != 3 or not len(du)
            or q.shape != (len(du) + 1, 3)
            or not np.isfinite(du).all() or not np.isfinite(q).all()
            or np.any(du != np.rint(du)) or np.any(q != np.rint(q))):
        raise ValueError("Expected N pitch increments and N+1 encoder reads in whole counts")
    x = np.lib.stride_tricks.sliding_window_view(
        np.pad(du, ((TAPS - 1, 0), (0, 0))), TAPS, axis=0)
    return x[:, :, ::-1], np.diff(q, axis=0)


class Response:
    """Regularized sufficient statistics shared across movement boundaries."""

    def __init__(self):
        self.gram = np.tile(16. * np.eye(TAPS), (3, 1, 1))
        self.rhs = np.tile(16. * NEUTRAL, (3, 1))
        self.intervals = 0

    def learn(self, du, q):
        x, y = increments(du, q)
        self.gram += np.einsum('tak,taj->akj', x, x)
        self.rhs += np.einsum('tak,ta->ak', x, y)
        self.intervals += len(du)

    def coefficients(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]

    def evidence(self):
        if not self.intervals:
            return None
        step = self.coefficients().cumsum(axis=1)
        return step[:, [2, 4, 7]].ravel()


def _ridge(x, y):
    return np.linalg.solve(x.T @ x + .1 * len(x) * np.eye(x.shape[1]), x.T @ y)


def _standardize(a):
    mean = a.mean(axis=0)
    scale = np.maximum(1.e-8, a.std(axis=0))
    return (a - mean) / scale, mean, scale


def _interaction(optics, motion):
    return np.einsum("ri,raj->raij", optics, motion).reshape(-1, optics.shape[1] * motion.shape[2])


def fit(visual, evidence, score, sign="all"):
    """Each row is one release. The second dimension is the matched arm index.

    Subtraction cancels a nuisance effect shared by all arms of that release.
    The sign controls mask advantages before estimating either component.
    """
    visual, evidence, score = (np.asarray(a, float) for a in (visual, evidence, score))
    if (visual.ndim != 2 or visual.shape[1] != 2 or evidence.ndim != 3
            or evidence.shape[0] != len(visual) or evidence.shape[2] != 9
            or score.shape != (*evidence.shape[:2], len(OFFSETS))
            or not all(np.all(np.isfinite(a)) for a in (visual, evidence, score))):
        raise ValueError("Expected one optical pair and a matched arm panel per release")
    advantage = score - score[:, :, :1]
    if sign == 'positive':
        advantage = np.maximum(advantage, 0.)
    elif sign == 'negative':
        advantage = np.minimum(advantage, 0.)
    elif sign != 'all':
        raise ValueError(sign)
    v, vm, vs = _standardize(visual)
    z, am, ast = _standardize(evidence.reshape(-1, 9))
    z = z.reshape(evidence.shape)
    v = np.column_stack([np.ones(len(v)), v])
    common = advantage.mean(axis=1)
    residual = advantage - common[:, None, :]
    # Center the regressors as well as the outcomes. Arm variation within
    # releases is the only evidence used to estimate the interaction.
    x = _interaction(v, z - z.mean(axis=1, keepdims=True))
    return dict(optical_center=vm, optical_scale=vs, arm_center=am, arm_scale=ast,
                average=_ridge(v, common),
                differential=_ridge(x, residual.reshape(len(x), -1)))


def values(model, visual, evidence):
    """Score all phase arguments with one affine readout, before the first write."""
    v = (np.asarray(visual) - model['optical_center']) / model['optical_scale']
    v = np.r_[1., v]
    mean = v @ model['average']
    if evidence is None:
        return mean
    z = (np.asarray(evidence) - model['arm_center']) / model['arm_scale']
    return mean + np.outer(v, z).ravel() @ model['differential']


def optics(frame):
    """Initial horizon and incoming speed available at authorization."""
    opening = frame['opening']
    return np.array([frame['choice']['originalH'], opening['rise'] / opening['ratio']])


def inputs(frame, origin, baseline, weights, vector):
    """Current coefficients for CL1608. No later frames or simulated arm parameters."""
    c, opening = frame['choice'], frame['opening']
    row = baseline.copy()
    speed = opening['rise'] / opening['ratio']
    for i, offset in enumerate(OFFSETS[vector]):
        if offset:
            def raw(body):
                return phase_vector(c['originalH'] + offset, speed, body, c['ratio'],
                                    origin[i], i) @ weights
            j = 2 + 11 * i
            row[j] = raw(.45)
            row[j + 1] = raw(.77) - row[j]
    return row


def phase_vector(h, speed, body, ratio, origin, axis):
    """Scalar form of CL1600's trained phase basis."""
    centers = np.arange(10., -25., -2.)
    blend = np.exp(-.5 * ((np.clip(h, -25., 11.) - centers) / 1.55) ** 2)
    blend /= blend.sum()
    x = np.array([1., np.clip((speed - 2.1) / .35, -1.5, 1.5),
                  np.clip((body - .45) / .32, -1.5, 1.5), np.clip((ratio - .65) / .15, -1.5, 1.5),
                  origin / 14., axis - 1., abs(axis - 1.), float(ratio != .55)])
    return (blend[:, None] * x).ravel()
