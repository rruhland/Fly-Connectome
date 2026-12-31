"""CL2004. Learned direct reach from the ordinary cue with optional feedback."""
import numpy as np

from .high_window_player import readout, renewed, ramp

ROLES = ("cue", "optical", "measured")
SCALE = np.array([.067, .038, .048, .42, .48, .53])
BLEND = np.array([4., 6., 5., 4., 4.])


def read(bank, f):
    keys, weights = bank
    z = readout((keys-f)/SCALE, weights, count=48)
    z[10] += 60.*f[2]
    return z


def reach(z, start, previous, n):
    """Smooth a transit into the learned terminal velocity on each joint."""
    q, v, t = z[:5], z[5:10], z[10]
    k = np.arange(n+1)[:, None]
    width = np.clip(t-5., 1., BLEND)
    interval = max(1., min(3., t-max(width)-2.))
    begin = ramp(k, interval)
    end = ramp(k-t+width+2., 4.)
    release = ramp(k-t-1., 4.)
    rate = (q-start-width*v-.5*interval*previous)/np.maximum(t-width-.5*interval, 1.)
    return start+(k-begin)*previous+(begin-end)*rate+(end-release)*v


class Drive:
    """One forecast at cue and at most one public revision. No rollout."""
    def __init__(self, bank, limits, forecast, previous, role):
        if role not in ROLES:
            raise ValueError(role)
        self.bank = bank
        self.limits = np.asarray(limits)[:, :5]
        self.forecast = np.asarray(forecast)
        self.previous = np.array(previous[:5])
        self.role = role
        self.history = []
        self.revision = None

    def issue(self, k, q, ref, packet):
        if k >= 46:
            return np.zeros(5)
        if k != len(self.history):
            raise ValueError("Out of order joint sample")
        q, ref = np.asarray(q)[:5], np.asarray(ref)[:5]
        stride, lo, hi = self.limits
        change = q-self.previous
        if not k:
            self.path = reach(read(self.bank, self.forecast), ref, np.zeros(5), 46)
        self.history.append(packet)
        if self.role != "cue" and self.revision is None:
            pair = renewed(self.history)
            if pair is not None:
                tick, fresh = pair
                assert tick == k
                z = read(self.bank, fresh)
                z[10] -= k
                if z[10] >= 8. and fresh[1] >= 1.12 and abs(fresh[0]) < .25:
                    if self.role == "measured":
                        start, velocity = q, change
                    else:
                        start, velocity = ref, self.path[k]-self.path[k-1]
                    self.path[k:] = reach(z, start, velocity, 46-k)
                    self.revision = k
        goal = self.path[k+1]
        if self.role == "measured":
            wanted = goal-self.path[k]
            lag = self.path[k]-q
            goal = goal+.18*wanted+np.clip(.43*lag+.35*(wanted-change), -.034, .034)
        self.previous = q.copy()
        return np.clip((np.clip(goal, lo, hi)-ref)/stride, -.8, .8)
