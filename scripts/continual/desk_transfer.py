"""CL1860. Compare finite impulse fits inside and outside a practiced population.

A movement has increments u[t] issued after each q[t]. All units are counts.
No simulator, device, physical outcome labels or future commands in this module.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import response_library as prior


def impulses(models):
    v = np.asarray(models, float)
    if v.ndim != 3 or v.shape[1:] != (3, 8) or not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected a nonempty population of three eight-tap responses")
    return v


def extended(models):
    """Delay by up to two reads, retaining exactly the same eight-tap support."""
    v = impulses(models)
    return np.concatenate([v, *(np.pad(v[:, :, :-k], ((0, 0), (0, 0), (k, 0)))
                                  for k in (1, 2))])


@dataclass(frozen=True)
class Tape:
    u: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        if (not len(self.u) or self.u.shape != (len(self.u), 3)
                or self.q.shape != (len(self.u) + 1, 3)
                or not np.isfinite(self.u).all() or not np.isfinite(self.q).all()):
            raise ValueError("Bracket each command with finite three-axis encoder readings")

    def examples(self, length=None, shift=False):
        x = prior.window(self.u)
        y = np.diff(self.q, axis=0)
        if shift:
            y = np.roll(y, 1, axis=0)
        return x[:length], y[:length]


def stack(tapes, length=None, shift=False):
    return tuple(np.concatenate(v) for v in zip(
        *(t.examples(length, shift) for t in tapes), strict=True))


@dataclass(frozen=True)
class Fit:
    taps: np.ndarray
    objective: float
    lower: float
    witness: np.ndarray
    indices: np.ndarray
    mass: np.ndarray


def solve(x, y, population=None):
    """Least absolute deviations, optional convex mixture, checked by duality.

    For any |s| <= 1 the loss of every mixture exceeds
        y @ s - max(population @ (x.T @ s)).
    Optimize this lower bound. An auxiliary 8-vector keeps the constraint
    matrix small on long tapes. Recover primal weights from dual prices.
    With unrestricted taps impose x.T @ s = 0 instead.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (y.ndim != 1 or x.shape != (len(y), 8) or not len(y)
            or not np.isfinite(y).all() or not np.isfinite(x).all()):
        raise ValueError("Expected finite scalar targets with eight histories each")
    n = len(y)
    if population is None:
        args = dict(c=-y, A_eq=x.T, b_eq=np.zeros(8), bounds=(-1., 1.))
    else:
        v = np.asarray(population, float)
        if v.ndim != 2 or v.shape[1] != 8 or not len(v) or not np.isfinite(v).all():
            raise ValueError("Expected finite impulses")
        from scipy.sparse import csr_matrix, hstack
        rows = hstack([csr_matrix((len(v), n)), csr_matrix(v), -np.ones((len(v), 1))])
        args = dict(c=np.r_[-y, np.zeros(8), 1.], A_eq=np.c_[x.T, -np.eye(8), np.zeros(8)],
                    b_eq=np.zeros(8), A_ub=rows, b_ub=np.zeros(len(v)),
                    bounds=[(-1., 1.)]*n + [(None, None)]*9)
    with warnings.catch_warnings():
        # SciPy passes native HiGHS thread settings through verbatim.
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        r = linprog(**args, method="highs-ds", options={"threads": 1})
    if not r.success:
        raise RuntimeError(r.message)
    s = np.clip(r.x[:n], -1., 1.)
    direction = x.T @ s
    if population is None:
        if np.max(np.abs(direction)) > 1.e-6:
            raise ArithmeticError("Free fit has infeasible dual")
        w = -r.eqlin.marginals
        bound = y @ s
        indices, mass = np.empty(0, int), np.empty(0)
    else:
        raw = np.maximum(0., -r.ineqlin.marginals)
        if abs(raw.sum()-1.) > 1.e-6:
            raise ArithmeticError("Mixture has invalid mass")
        indices = np.flatnonzero(raw)
        mass = raw[indices] / raw.sum()
        w = mass @ v[indices]
        bound = y @ s - np.max(v @ direction)
    loss = abs(y-x@w).sum()
    if abs(loss-bound) > 1.e-6 * max(1., loss):
        raise ArithmeticError("Primal and dual costs disagree")
    return Fit(w, loss, bound, s, indices, mass)


def forecast(x, taps):
    """Read 1 and read 2 displacement if the present write is held."""
    first = np.sum(taps*x, axis=-1)
    following = np.sum(taps[..., 1:]*x[..., :-1], axis=-1)
    return np.stack([first, first + following], axis=-2)


def learn(tapes, models, population=None, shift=False):
    """Fit only completed movements. All roles have the same prior center."""
    center = impulses(models).mean(0)
    if not tapes:
        return center
    x, y = stack(tapes, shift=shift)
    # Eight absolute coefficient penalties with the weight of eight counts.
    return np.stack([solve(np.vstack([x[:, j], 8.*np.eye(8)]),
                           np.r_[y[:, j], 8.*center[j]],
                           None if population is None else population[:, j]).taps
                     for j in range(3)])


def stream(actor, tape):
    actor.start()
    values = [actor.step(tape.q[i], u) for i, u in enumerate(tape.u)]
    actor.step(tape.q[-1])
    return np.stack(values)


def chronological(tapes, models, freeze=10):
    """Only earlier movements supply coefficients. No setup IDs or selected probes."""
    models = impulses(models)
    delayed = extended(models)
    online = dict(carry=prior.Library(models), reset=prior.Library(models, "reset"),
                  recursive=prior.Recursive(models))
    earlier = []
    for tape in tapes:
        free = learn(earlier, models)
        if len(earlier) <= freeze:
            frozen = free.copy()
        fits = dict(free=free, mixture=learn(earlier, models, models),
                    delayed=learn(earlier, models, delayed), frozen=frozen,
                    latest=learn(earlier[-1:], models), shifted=learn(earlier, models, shift=True))
        # Every row of x contains only commands up to that read. The only
        # actors updating inside the movement consume one pair at a time.
        x = prior.window(tape.u)
        predictions = {k: forecast(x, v) for k, v in fits.items()}
        predictions.update({k: stream(v, tape) for k, v in online.items()})
        yield fits, predictions
        earlier.append(tape)
