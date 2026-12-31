"""Online scalar response adaptation. No files, surfaces, clocks or simulator inputs."""
import numpy as np


class Recall:
    """Predict a scalar offset from a posterior, with occasional changes of context.

    An observation can reinforce a long-run component as well as changing the
    current belief. A heavy-tailed likelihood keeps a bad reading recoverable.
    """
    def __init__(self, scale, spread, retain=True, hazard=.08):
        self.scale = float(scale)
        self.spread = float(spread)
        if not (0. < scale < 1. and 0. < spread < 1. and 0. <= hazard <= 1.):
            raise ValueError("invalid dispersion or hazard")
        self.retain = bool(retain)
        self.hazard = float(hazard)
        self.grid = np.linspace(-.4, .4, 321)
        base = (1. + .25 * (self.grid / spread) ** 2) ** -2.5
        self.base = base / base.sum()
        self.active = self.base.copy()
        self.counts = 12. * self.base

    def read(self):
        return float(self.active @ self.grid)

    def observe(self, residual):
        if not np.isfinite(residual):
            raise ValueError("nonfinite outcome")
        returning = self.counts / self.counts.sum() if self.retain else self.base
        restart = .75 * returning + .25 * self.base
        mixed = (1. - self.hazard) * self.active + self.hazard * restart
        posterior = mixed * (1. + .25 * ((residual - self.grid) / self.scale)**2) ** -2.5
        if not np.isfinite(posterior.sum()) or posterior.sum() <= 0.:
            raise ValueError("invalid posterior")
        self.active = posterior / posterior.sum()
        if self.retain:
            self.counts += self.active


def design(tangent, inward, spin=None):
    """Centered quadratic in local incident velocities, extra spin for an audit only."""
    x = np.asarray(tangent) / 2. - 1.
    z = (np.asarray(inward) - 7.) / 3.
    values = [np.ones_like(x), x, z, x*z, x*x, z*z]
    if spin is not None:
        w = np.asarray(spin) / 500.
        values.extend([w, x*w, z*w, w*w, w*w*w, z*w*w, z*z*w, x*w*w])
    return np.stack(values, axis=-1)


def center(x):
    return float(np.median(np.abs(x - np.median(x)))*1.4826)


class Curves:
    """Share a conditional mean across equally weighted donor surfaces."""
    def __init__(self, surfaces):
        # Each separate dataset is n x 5 [in_x, in_normal, out_x, out_normal, spin].
        self.constant = np.mean([np.mean(a[:, 3]/a[:, 1]) for a in surfaces])
        results = []
        for diagnostic in (False, True):
            xx, xy = 0., 0.
            for a in surfaces:
                x = design(a[:, 0], a[:, 1], a[:, 4] if diagnostic else None)
                y = np.column_stack([a[:, 3]/a[:, 1], a[:, 2]-a[:, 0]])
                xx = xx+x.T@x/len(a)
                xy = xy+x.T@y/len(a)
            results.append(np.linalg.solve(xx + .002*np.eye(len(xx)), xy))
        self.weights, self.diagnostic = results
        errors = [a[:, 3]/a[:, 1] - design(a[:, 0], a[:, 1]) @ self.weights[:, 0] for a in surfaces]
        self.scale = float(max(.01, np.median([center(e) for e in errors])))
        self.spread = float(max(.025, np.std([np.mean(e) for e in errors])))

    def instrument(self, x, v, spin):
        return np.asarray([v, 1.]) * (design(x, v, spin) @ self.diagnostic) + [0., x]


class Learner:
    """Call read before revealing the outgoing speed. No change notification."""
    labels = ("recall", "forget", "slow", "fast", "global", "frozen", "constant", "cold")

    def __init__(self, curves):
        self.model = curves
        self.filters = [Recall(curves.scale, curves.spread, keep) for keep in (True, False)]
        self.slow = self.fast = self.global_sum = self.cold_sum = 0.
        self.n = 0

    def read(self, x, v):
        if not (v > 0 and np.isfinite(v) and np.isfinite(x)):
            raise ValueError("invalid inward observation")
        ratio, drift = design(x, v) @ self.model.weights
        offsets = [r.read() for r in self.filters] + [self.slow, self.fast,
                                                       self.global_sum / (self.n+1.), 0.]
        cold = self.cold_sum / self.n if self.n else .5
        return v*np.r_[ratio + np.array(offsets), self.model.constant, cold], float(x + drift)

    def observe(self, x, v, out):
        if not (v > 0 and np.isfinite(v) and np.isfinite(x) and np.isfinite(out)):
            raise ValueError("invalid observation")
        estimate = float(design(x, v) @ self.model.weights[:, 0])
        ratio = out / v
        e = ratio - estimate
        for r in self.filters:
            r.observe(e)
        self.slow += .15*(e - self.slow)
        self.fast += .50*(e - self.fast)
        self.global_sum += e
        self.cold_sum += ratio
        self.n += 1
