"""CL1960. Retrieve rear-drive joint rates after incoming optical evidence."""
import numpy as np

from .free_intercept import ramp
from .high_window_player import code, readout, rejoin, CUE
from .stroke_phase import renewed


class Forecast:
    """Learn a forecast and remaining time to the usual cue from earlier reads."""
    def __init__(self, games, mode='fixed'):
        self.mode = mode
        x, y = [], []
        for g in games:
            obs = g['points'][0]['obs']
            for last, request in zip(g['requests'], g['requests'][1:]):
                end = request['tick']
                start = next(t for t in range(last['tick']+1, end+1) if obs[t][0])
                first = next(t for t in range(start, end+1)
                             if obs[t][1] is not None and obs[t][1][4] < -.85)
                i = first+3
                if i < end and obs[i][1] is not None:
                    x.append(obs[i][1])
                    y.append([*request['choice']['f'], end-i])
        self.prior = np.array(x), np.array(y)
        self.x, self.y = self.prior

    def begin(self):
        if self.mode == 'reset':
            self.x, self.y = self.prior

    def read(self, packet):
        return readout((self.x-packet)/CUE, self.y)

    def add(self, packet, f, lead):
        if self.mode in ('carry', 'reset') and packet is not None:
            self.x = np.vstack((self.x, packet))
            self.y = np.vstack((self.y, np.r_[f, lead]))


def steer(z, start, limits, n=46, previous=None):
    """Continue from a reached reference. Reserve a four-read terminal drive."""
    step, lo, hi = limits
    goal, end, time = z[:5], z[5:10], z[10]
    track = np.zeros(5) if previous is None else previous*step
    blend = min(3., max(1., time-7.))
    k = np.arange(n+1)
    a = ramp(k, blend)
    b = ramp(k-time+6., 4.)
    c = ramp(k-time-1., 4.)
    v = (goal-start-4.*end-.5*blend*track)/max(time-4.-.5*blend, 2.)
    path = start + (k-a)[:, None]*track + (a-b)[:, None]*v + (b-c)[:, None]*end
    return np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)


class Incoming:
    """Causal preparation. The ordinary recovery has already ended."""
    def __init__(self, initial, limits, forecast, bank):
        self.ready = np.array(initial)
        self.ref = self.ready.copy()
        self.limits = limits
        self.forecast = forecast
        self.bank = bank
        self.first = self.packet = self.predicted = self.proposal = None
        self.t = 0
        self.last = np.zeros(5)

    def write(self, packet):
        k = self.t
        self.t += 1
        if self.first is None and packet is not None and packet[4] < -.85:
            self.first = k
        if self.first is not None and k == self.first+3 and packet is not None:
            self.packet = packet
            self.predicted = self.forecast.read(packet)
            x, h = self.predicted[:2]
            if self.first >= 16 and abs(x) > .085 and h > 1.20:
                z = code(self.bank, self.predicted[:6])
                z[10] += max(4., self.predicted[6])
                self.proposal = steer(z, self.ref, self.limits)
        self.last = np.zeros(5)
        if self.proposal is not None and k-self.first-3 < len(self.proposal):
            self.last = self.proposal[k-self.first-3]
        step, lo, hi = self.limits
        self.ref = np.clip(self.ref+step*self.last, lo, hi)
        return self.last

    def cue(self, f):
        if self.packet is not None:
            self.forecast.add(self.packet, f, self.t-self.first-3)
        return bool(self.proposal is not None and f[0]*np.sign(self.predicted[0]) > .065 and f[1] > 1.17)

    def stroke(self, f, ordinary, active, update=None):
        """A second optical read can revise remaining rates only after that read."""
        if not active:
            return rejoin(ordinary, self.ref-self.ready, f, self.limits)
        z = code(self.bank, f)
        tape = steer(z, self.ref, self.limits, previous=self.last)
        if update is None:
            return tape
        k, observed = update
        if observed[0]*f[0] <= 0. or abs(observed[0]) < .055:
            return tape
        z = code(self.bank, observed)
        z[10] -= k
        if z[10] < 9.:
            return tape
        current = self.ref+self.limits[0]*tape[:k].sum(axis=0)
        tape[k:] = steer(z, current, self.limits, n=len(tape)-k, previous=tape[k-1])
        return tape
