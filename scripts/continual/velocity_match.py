"""CL1915. Estimate velocity at the first camera forecast from public joints only."""
import numpy as np

from .phase_motor import features

TAPS = 8
GENERIC = np.tile([0., .25, .35, .20, .10, 0., 0., 0.], (3, 1))
ROLES = ("base", "generic", "ready", "carry", "wrong", "opposite")


def readings(issued, encoder):
    """Pair a delta on the next read with the previous eight commanded deltas.

    Inputs are integer counts starting one (quiet) read before activation.
    """
    u, q = np.asarray(issued, float), np.asarray(encoder, float)
    if u.shape != q.shape or u.ndim != 2 or u.shape[1] != 3 or len(u) < 3:
        raise ValueError("Need aligned pitch readings including one quiet sample")
    du = np.pad(np.diff(u, axis=0)[:-1], ((TAPS-1, 0), (0, 0)))
    x = np.lib.stride_tricks.sliding_window_view(du, TAPS, axis=0)[:, :, ::-1]
    return x, np.diff(q[1:], axis=0)


class Memory:
    """Separate sufficient statistics for the response of each pitch joint."""
    def __init__(self):
        self.mass = np.zeros((3, TAPS, TAPS))
        self.drive = np.zeros((3, TAPS))

    def learn(self, issued, encoder):
        x, y = readings(issued, encoder)
        self.mass += np.einsum("tji,tjk->jik", x, x)
        self.drive += np.einsum("tji,tj->ji", x, y)

    def estimate(self, ready, wrong=False):
        order = slice(None, None, -1 if wrong else 1)
        a = self.mass[order] + 64.*np.eye(TAPS)
        b = self.drive[order] + 64.*np.asarray(ready)
        return np.linalg.solve(a, b[..., None])[..., 0]


def contribution(horizon, response):
    """Map each command increment to mean movement around fractional horizon."""
    j = np.arange(int(np.ceil(horizon)) + 3)
    # Tap 0 predicts change from t to t+1, centered at t+.5.
    lag = horizon - j - .5
    return np.stack([np.interp(lag, np.arange(-1, TAPS+1), np.r_[0., w, 0.])
                     for w in response], axis=1)


def correction(horizon, weights, ready, response):
    """Solve each pitch's velocity residual with zero net requested displacement."""
    ready, response = np.asarray(ready), np.asarray(response)
    if ready.shape != (3, TAPS) or response.shape != ready.shape or not (
            np.isfinite(ready).all() and np.isfinite(response).all()
            and 0 < horizon <= 60 and np.isfinite(weights).all() and len(weights) == 21):
        raise ValueError("Invalid response, initial horizon or motor")
    gain = contribution(horizon, response)
    phase = np.arange(len(gain)) - horizon
    phi = features(len(gain), horizon)
    body = np.clip((ready[:, :3].sum(axis=1)-.45)/.32, -1.5, 1.5)
    nominal = (phi @ weights[:10])[:, None] + np.outer(phi @ weights[10:20], body)
    predicted = (np.clip(nominal, -8, 8) * gain).sum(axis=0)
    need = np.minimum(0., -6. - predicted)
    active = (phase >= -5) & (phase <= 2)
    size = active.sum()
    # A second-difference penalty including the two edges of the correction.
    diff = np.diff(np.pad(np.eye(size), ((2, 2), (0, 0))), n=2, axis=0)
    metric = np.eye(size) + .6 * (diff.T @ diff)
    shape = np.linalg.solve(metric, np.column_stack([gain[active], np.ones(size)]))
    steady = shape[:, -1:]
    free = shape[:, :3] - steady * shape[:, :3].sum(axis=0)/steady.sum()
    delta = free * need / (.01 + np.sum(free * gain[active], axis=0))
    out = np.zeros_like(gain)
    out[active] = delta / np.maximum(1., np.max(abs(delta), axis=0)/6.)
    return out, predicted
