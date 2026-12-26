"""CL1527. Identify short joint responses during the opening, then read out rates."""
from dataclasses import dataclass, field

import numpy as np

# FIR taps map a change issued at tick i to encoder changes over i+1 ... i+7.
PRIOR = np.tile([.01, .17, .24, .19, .14, .09, .04], (3, 1))
CENTERS = np.arange(3., -8., -2.)
WIDTH = 6*len(CENTERS)
LIMIT = .75


def design(issued, encoders):
    """Only commands *before* the final encoder read can explain these changes."""
    u = np.array(issued, float)
    y = np.diff(np.array(encoders, float), axis=0)
    if u.shape != y.shape or u.ndim != 2 or u.shape[1] != 3 or len(u) == 0:
        raise ValueError('Need three ordered joint traces and an initial reading')
    d = np.diff(u, axis=0, prepend=u[:1])
    # Stored command stream starts at rest, before permission.
    x = np.lib.stride_tricks.sliding_window_view(np.pad(d, ((6, 0), (0, 0))), 7, axis=0)
    return x[:, :, ::-1], y


@dataclass
class Memory:
    gram: np.ndarray = field(default_factory=lambda: np.tile(np.eye(7)*36, (3, 1, 1)))
    cross: np.ndarray = field(default_factory=lambda: 36*PRIOR)

    def observe(self, issued, encoders):
        x, y = design(issued, encoders)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError('Incomplete joint history')
        self.gram += np.einsum('tai,taj->aij', x, x)
        self.cross += np.einsum('tai,ta->ai', x, y)
        return np.linalg.solve(self.gram, self.cross[..., None])[..., 0]


def activation(h, origin, taps):
    """Conditional basis for one exchange, with a joint-specific estimate of lag."""
    fast = np.clip((taps[..., :3].sum(-1)-.42)/.35, -1.6, 1.6)
    # Faster joints need less lead at a comparable optical arrival.
    phase = h + .65*fast
    weight = np.exp(-.5*((phase[..., None]-CENTERS)/1.15)**2)
    weight /= weight.sum(axis=-1, keepdims=True)
    shoulder = np.broadcast_to((fast[..., :1]-fast[..., 1:2])*.5, fast.shape)
    room = np.broadcast_to(origin/12, fast.shape)
    context = np.stack([np.ones_like(fast), fast, shoulder, room], axis=-1)
    return weight, context


def policy(coefficients, state, u, v):
    """An absolute desired rate per joint. The existing write limits still apply."""
    w, context = state
    terms = np.einsum('bai,bij->baj', w, coefficients.reshape(-1, len(CENTERS), 6))
    return (terms[..., :4]*context).sum(-1) + terms[..., 4]*u/24 + terms[..., 5]*v/8


def limit(request, v, bound):
    return np.clip(np.floor(request+.5), np.maximum(-8, v-bound), np.minimum(8, v+bound))
