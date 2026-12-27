"""CL1878. A local lag and velocity correction to any causal motor estimate."""
import numpy as np

ROLES = ("landing", "fast", "fixed", "reverse", "rotate", "no_lag", "no_residual", "lock")
STEP = 360./4096.


def vector(v):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected three finite pitch increments")
    return a


class Transient:
    """All units are increments in encoder counts per read. Reset at activation."""

    def __init__(self):
        self.previous = np.zeros(3)
        self.delay = np.zeros(3)
        self.residual = np.zeros(3)
        self.variance = np.full(3, .49)
        self.pending = None

    def predict(self, baseline):
        if self.pending is not None:
            raise RuntimeError("Missing receipt")
        m = vector(baseline).copy()
        x = self.previous - m
        y = m + self.delay*x + self.residual
        self.pending = m, x, y
        return y.copy()

    def observe(self, change):
        if self.pending is None:
            raise RuntimeError("Predict before observing")
        y = vector(change)
        m, x, predicted = self.pending
        k = self.variance*x/(.75**2+self.variance*x*x)
        self.delay = np.clip(self.delay+k*np.clip(y-predicted, -3., 3.), -.75, 1.5)
        self.variance = (1.-k*x)*self.variance+.01
        self.residual = np.clip(.5*(y-m-self.delay*x), -1.5, 1.5)
        self.previous = m
        self.pending = None


def overlay(baseline, observed):
    if len(baseline) != len(observed):
        raise ValueError("Expected matched receipts")
    model = Transient()
    pred, states = [], []
    for m, y in zip(baseline, observed, strict=True):
        pred.append(model.predict(m))
        model.observe(y)
        states.append(np.r_[model.delay, model.residual])
    return np.array(pred), np.array(states)


def replay(memory, writes, readings):
    """Independent reconstruction of the table observer, ordered joint updates."""
    if len(writes) + 1 != len(readings):
        raise ValueError("Require both ends of each interval")
    w = np.array(memory[:24]).copy()
    p = np.array(memory[24:]).reshape(24, 24).copy()
    history = np.zeros((3, 8))
    preds = []
    change = np.diff(readings, axis=0)
    for issued, y in zip(writes, change, strict=True):
        history[:, 1:] = history[:, :-1].copy()
        history[:, 0] = issued
        preds.append((w.reshape(3, 8)*history).sum(1))
        for j in range(3):
            x = np.zeros(24)
            x[j*8:(j+1)*8] = history[j]*STEP
            g = p @ x
            k = g/(1+x@g)
            w += k*(y[j]*STEP-w@x)
            p -= np.outer(k, g)
    fast, states = overlay(preds, change)
    return np.array(preds), fast, states


def policy(base, basis, weights, modes, revision=None):
    """Pack public, contemporaneous coefficients into unused readout slots."""
    count = len(modes)
    if np.shape(weights) != (count, 12) or not np.isfinite(weights).all():
        raise ValueError("Expected twelve finite coefficients per player")
    if base.shape != (len(basis), 35) or basis.shape != (len(base), 4):
        raise ValueError("Expected four public clock features")
    out = np.repeat(base[None], count, axis=0)
    slots = out[:, :, 2:].reshape(count, len(base), 3, 11)
    if slots[:, :, :, 7:].any():
        raise ValueError("Reserved channels in use")
    slots[:, :, :, 7] = np.array([ROLES.index(m) for m in modes])[:, None, None]
    if revision is not None:
        # The revision itself still uses this tick's fresh estimate.
        for i, m in enumerate(modes):
            if m == "lock":
                slots[i, revision+1:, :, 7] = len(ROLES)
    slots[:, :, :, 8:] = (basis@np.array(weights).reshape(count, 4, 3))[:, :, None, :]
    return out
