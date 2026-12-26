"""CL1503. Public feedback for a requested return, in 30 Hz encoder counts."""
import cmath

import numpy as np

STEP = 360/4096
# CL1040 tangent at Ready in mm per pitch count.
LEVER = STEP*np.array([-4.935509953355506, -5.402940663393266, -4.153562072358399])


def counts(vector):
    x = np.asarray(vector, float)/STEP
    if x.shape != (5,) or not np.all(np.isfinite(x)) or not np.allclose(x, np.rint(x), rtol=0, atol=1e-7):
        raise ValueError('Need five encoder counts in degrees')
    return np.rint(x).astype(int)


class Mode:
    """Accumulate a damped mode from encoder travel and pending increments."""

    def __init__(self, model, taps):
        self.p = cmath.exp(complex(-model['d'], model['w'])/30.)
        self.gain = model['gain']
        h = np.asarray(taps, float)
        if h.shape != (3, 8) or not np.all(np.isfinite(h)) or not 0 <= self.gain <= 1:
            raise ValueError('Invalid learned response')
        # Carry the complex sum at the present time, with pending responses
        # referred back to now. A write j ticks ago has 8-j taps left.
        self.weights = np.array([LEVER*(h[:, j:] @ self.p**(-np.arange(1, 9-j)))
                                 for j in range(8)])
        self.motion = 0j
        self.last = None

    def read(self, q):
        z = q[1:4] @ LEVER
        if self.last is not None:
            self.motion = self.p*self.motion + z-self.last
        self.last = z

    def shift(self, u, left, remaining):
        if left <= 1:
            return np.zeros(3)
        # Uniform remaining increments have this closed-form moment. Moving
        # one count earlier gives its difference from the other writes.
        delta = np.diff(np.asarray(u[-8:])[:, 1:4], axis=0)[::-1]
        pending = (self.weights[1:1+len(delta)]*delta).sum()
        initial = self.p**(left-1)
        rest = (1-initial)/((1-self.p)*(left-1))
        average = (initial+(left-1)*rest)/left
        residue = initial*(self.motion+pending) + average*(self.weights[0] @ remaining)
        sensitivity = (initial-rest)*self.weights[0]
        scale = self.gain/(.05+np.vdot(sensitivity, sensitivity).real)
        return np.clip(-scale*(sensitivity.conj()*residue).real, -2., 2.)


class Return:
    """Monotone reference. Only public reads and accepted writes enter this state."""

    def __init__(self, origin, history, *, fast=False, model=None, taps=None):
        self.mode = Mode(model, taps) if model is not None else None
        self.goal = counts(origin)
        self.history = []
        for q, u in history:
            if self.mode:
                self.mode.read(counts(q))
            self.history.append(counts(u))
        self.start = self.history[-1]
        if max(abs(self.start*STEP).max(), abs(self.goal*STEP).max()) > 3:
            raise ValueError('Target outside return limits')
        steps = (abs(self.goal-self.start).max()+1)//2
        self.duration = int(steps+(2 if steps and not fast else 0))
        if self.duration > 30:
            raise ValueError('Unreachable within the return interval')
        self.index = 0

    def action(self, encoder):
        q = counts(encoder)
        n = self.duration-self.index
        if n <= 0:
            return (self.goal*STEP).tolist()
        prev = self.history[-1]
        remaining = self.goal-prev
        position = self.start+(self.goal-self.start)*(self.index+1)/self.duration
        if self.mode:
            self.mode.read(q)
            position[1:4] += self.mode.shift(self.history, n, remaining[1:4])
        desired = np.floor(position+.5).astype(int)
        sign = np.sign(remaining)
        low = np.maximum(0, abs(remaining)-2*(n-1))
        high = np.minimum(2, abs(remaining))
        now = prev+sign*np.clip(sign*(desired-prev), low, high)
        self.index += 1
        self.history.append(now)
        return (now*STEP).tolist()
