"""CL1959. Public sensory and actual reference history for direct pitch control."""
import numpy as np

from . import field_rates as rates

WIDTH = rates.WIDTH + 12
DIM = WIDTH * 3


def inherit(weights):
    w = np.zeros((3, WIDTH))
    w[:, :rates.WIDTH] = weights.reshape(3, rates.WIDTH)
    return w.ravel()


class Motor:
    """One independent history per active offer. No assumption of write success."""
    def __init__(self, weights, count=1, *, history=True):
        w = np.asarray(weights, dtype=float)
        if w.shape not in ((DIM,), (count, DIM)) or not np.isfinite(w).all():
            raise ValueError("Invalid acquired motor")
        self.w = w.reshape(-1, 3, WIDTH).copy()
        self.history = history
        self.trace = np.zeros((9, count, 6))

    def step(self, ref, rate, q, dq, gap, speed, active):
        """All pitch inputs (n,3) in counts. The last acknowledged rate is an input."""
        common = rates.basis(ref, rate, q, dq, gap, speed)
        out = self.raw(common, rate, dq, active)
        return np.where(active[:, None], rates.bound(out, ref, rate), 0.)

    def raw(self, common, rate, dq, active):
        out = np.sum(self.w[:, :, :rates.WIDTH] * common, axis=-1)
        if self.history:
            # Signed movement and response at short, medium and long latencies.
            # Treat pre-activation time as absent, including the camera history.
            h = self.trace
            h[1:] = h[:-1]
            h[0, :, :3] = rate / 6.
            h[0, :, 3] = dq.mean(axis=1) / 5.
            h[0, :, 4] = common[:, 0, 1]
            h[0, :, 5] = common[:, 0, 2]
            h[0, ~active] = 0.
            x = h.reshape(3, 3, len(rate), 6).mean(axis=1)
            own = x[:, :, :3].transpose(1, 2, 0)
            obs = x[:, :, 3:].transpose(1, 0, 2).reshape(len(rate), 1, 9)
            out += np.sum(self.w[:, :, -12:-9] * own, axis=-1)
            out += np.sum(self.w[:, :, -9:] * obs, axis=-1)
        return out

    def infer(self, ref, rate, q, dq, cue):
        """Single session callback compatible with field_session.Session.infer."""
        return self.step(ref[None], rate[None], q[None], dq[None],
                         np.array([cue.height]), np.array([cue.speed]),
                         np.array([True]))[0]


class Residual(Motor):
    """Learn changes to an earlier motor in proportion to recent visible ascent."""
    def __init__(self, weights, count, *, history, parent):
        super().__init__(weights, count, history=history)
        self.parent = np.asarray(parent).reshape(1, 3, rates.WIDTH)
        if not np.isfinite(self.parent).all():
            raise ValueError("Invalid prior motor")
        self.up = np.zeros(count)

    def step(self, ref, rate, q, dq, gap, speed, active):
        x = rates.basis(ref, rate, q, dq, gap, speed)
        base = rates.bound((self.parent*x).sum(axis=2), ref, rate)
        g = self.evidence(gap, speed, active)
        delta = self.raw(x, rate, dq, active)
        return np.where(active[:, None], rates.bound(base + delta*g[:, None], ref, rate), 0.)

    def evidence(self, gap, speed, active):
        rise = np.maximum(speed, 0.)
        self.up = np.where(active, np.maximum(.94*self.up, rise), 0.)
        return np.clip((self.up if self.history else rise)/.72, 0., 1.)


class Reserve(Residual):
    """Weight corrections by recent optical evidence of a high rise."""
    def evidence(self, gap, speed, active):
        rise = np.maximum(speed-.16, 0.)
        projected = gap + rise*rise/(2*9.81)
        high = np.where(speed>0., np.clip((projected-.084)/.022, 0., 1.), 0.)
        self.up = np.where(active, np.maximum(.96*self.up, high), 0.)
        return self.up if self.history else high


class Deferred(Reserve):
    """Use only older evidence of reserve, so the earlier impulse develops."""
    def __init__(self, weights, count, *, history, parent):
        super().__init__(weights, count, history=history, parent=parent)
        self.recent = np.zeros((2, count))

    def evidence(self, gap, speed, active):
        self.up *= .90/.96
        new = super().evidence(gap, speed, active)
        old = self.recent[0].copy()
        self.recent[0] = self.recent[1]
        self.recent[1] = new
        return old if self.history else new
