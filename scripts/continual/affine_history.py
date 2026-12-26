"""CL1440. Local affine prediction of the next measured joint increment."""
import numpy as np

COUNT = 360/4096
WIDTH = 13


def affine(x, y, weights, query):
    """x[n, axis, feature], y[n, axis], weights[axis, n]. Empty prior predicts zero."""
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1.e-200)
    mean = np.einsum('an,naj->aj', w, x)
    level = np.einsum('an,na->a', w, y)
    # Include the intercept by centering the moments, without penalizing it.
    a = x.transpose(1, 0, 2)
    moment = (a * w[..., None]).transpose(0, 2, 1)
    covariance = moment @ a - mean[..., None] * mean[:, None, :]
    rhs = (moment @ y.T[..., None])[..., 0] - mean * level[:, None]
    slope = np.linalg.solve(covariance + .01*np.eye(WIDTH), rhs[..., None])[..., 0]
    return level + ((query-mean)*slope).sum(axis=1), level


class Surface:
    """Activation-relative degrees and public elapsed milliseconds. No source IDs."""

    def __init__(self, budget=2048):
        self.x = np.empty((budget, 3, WIDTH))
        self.y = np.empty((budget, 3))
        self.direction = np.empty((budget, 3))
        self.clock = np.empty(budget)
        self.n = 0
        self.begin()

    def begin(self):
        self.start = self.n
        self.index = 0
        self.u = self.q = np.zeros(3)
        self.pending = None
        self.last = None
        self.taps = np.zeros((3, 8))
        self.motion = np.zeros((3, 4))

    def tick(self, t, u, q, *, controls=False, frozen=None):
        u, q = np.array(u, float), np.array(q, float)
        if (u.shape != (3,) or q.shape != (3,) or not np.isfinite([u, q]).all()
                or not np.isfinite(t) or (self.last is not None and t <= self.last)):
            raise ValueError('Expected increasing time and three finite angles')
        if self.last is None:
            if t != 0 or q.any():
                raise ValueError('Expected relative time and encoder origins')
            self.opening = u / np.sqrt(u@u + (4*COUNT)**2)
        else:
            if self.n == len(self.x):
                raise ValueError('Memory budget exhausted')
            self.x[self.n] = self.pending
            self.y[self.n] = q - self.q
            self.direction[self.n] = self.opening
            self.clock[self.n] = self.cadence
            self.n += 1
        self.cadence = np.log(t / self.index) if self.index else np.nan
        self.index += 1
        self.last = t
        self.taps[:, 1:] = self.taps[:, :-1].copy()
        self.taps[:, 0] = u - self.u
        self.motion[:, 1:] = self.motion[:, :-1].copy()
        self.motion[:, 0] = q - self.q
        self.pending = np.column_stack((self.taps, self.motion, self.u - q))
        self.u, self.q = u, q
        return self.predict(controls, frozen)

    def predict(self, controls, frozen):
        x, y = self.x[:self.n], self.y[:self.n]
        dx = x - self.pending
        distance = np.einsum('naj,naj->an', dx, dx)
        state = (COUNT**2 + (7*distance + distance.sum(axis=0))/8)**-2
        d = self.direction[:self.n] - self.opening
        launch = np.exp(-2*np.einsum('ij,ij->i', d, d))
        dt = self.clock[:self.n] - self.cadence
        pace = np.exp(-8*np.where(np.isnan(dt), 0., dt)**2)
        mass = state * launch * pace
        pred, constant = affine(x, y, mass, self.pending)
        if not controls:
            return pred
        out = dict(local=pred, constant=constant)
        for name, w in [('uniform', np.ones_like(mass)), ('no_opening', state*pace),
                        ('no_clock', state*launch)]:
            out[name] = affine(x, y, w, self.pending)[0]
        for name, ids in [('reset', slice(self.start, None)), ('between', slice(self.start)),
                          ('frozen', slice(frozen))]:
            out[name] = affine(x[ids], y[ids], mass[:, ids], self.pending)[0] if (
                name != 'frozen' or frozen is not None) else pred
        return out
