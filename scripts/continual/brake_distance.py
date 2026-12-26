"""CL1595. Online pressure to decelerate from observed motion and remaining travel.

Pitch trajectories only. An empirical predictor, with no action or stop decision.
"""
import numpy as np

from .cross_axis import STEP
from .servo_distribution import WINDOW, quantile
from .servo_profile import Profile

DT = 1000 / 30


class Local:
    """Recover CL1406 local samples with an option to freeze all learning."""

    def __init__(self):
        self.body = Profile().body
        self.history = np.empty((0, 3, 10))
        self.reset()

    def reset(self):
        self.body.reset()
        self.last = self.x = self.forecast = None
        self.u = self.previous = self.velocity = np.zeros(3)

    def tick(self, u, q, learn=True):
        request, measured = u, q
        u, q = np.asarray(u, float) / STEP, np.asarray(q, float) / STEP
        delta = q - self.last if self.last is not None else np.zeros(3)
        if self.x is not None and learn:
            record = np.column_stack([self.x, delta, delta - self.forecast])
            self.history = np.concatenate([self.history[1-WINDOW:], record[None]])
        change = u - self.u
        forecast = self.body.tick(request, measured, learn)['adaptive'] / STEP
        x = np.column_stack([delta, self.velocity, .5*(self.u-q), change*.5, self.previous*.5,
                             forecast, np.sign(delta)*2, np.sign(change)])
        self.last, self.previous, self.u, self.velocity = q, change, u, delta
        self.x, self.forecast = x, forecast
        if not len(self.history):
            return forecast[None], np.ones((1, 3))
        data = np.concatenate([self.history, -self.history])
        dist = ((data[:, :, :8] - x)**2).sum(2)
        k = min(len(data), 25)
        near = np.argpartition(dist, k-1, axis=0)[:k]
        weight = 1 / (1 + np.take_along_axis(dist, near, axis=0))
        return forecast + np.take_along_axis(data[:, :, 9], near, axis=0), weight


class Brake:
    """Incremental per-axis fit. u, q and base in counts, time in milliseconds."""

    def __init__(self, *, lag=1, velocity_only=False, offset=True, timed=True, smooth=False):
        if lag not in (0, 1, 2):
            raise ValueError('Request age must be 0, 1 or 2 reads')
        self.lag, self.velocity_only, self.offset = lag, velocity_only, offset
        self.timed, self.smooth = timed, smooth
        self.energy = np.full((3, 2), 16.)
        self.cross = np.zeros((3, 2))
        self.decel = np.full(3, 8.)
        self.stops = np.full(3, 4.)
        self.rest = np.zeros(3)
        self.quiet = np.full(3, 4.)
        self.reset()

    def reset(self):
        self.last = self.time = None
        self.us = np.zeros((2, 3))
        self.n = 0
        self.small = np.zeros(3, bool)
        self.speed = np.zeros(3)

    def tick(self, stamp, u, q, base, learn=True):
        u, q = np.asarray(u), np.asarray(q)
        first = self.last is None
        if not first and stamp <= self.time:
            raise ValueError('Expected increasing read times')
        dy = np.zeros(3) if first else q - self.last
        v = dy if first or not self.timed else dy * (DT/(stamp-self.time))
        small = (abs(np.rint(dy)) <= 1) & (self.us[0] == self.us[1]) & (self.n >= 2)
        if learn and not first:
            dec = np.maximum(0, (self.speed-v) * np.sign(self.speed))
            self.decel += dec
            self.stops += dec > 0
            adjacent = self.small & small
            self.rest += (q - self.us[0]) * adjacent
            self.quiet += adjacent
            self.energy[self.index] += self.x**2
            self.cross[self.index] += self.x * (dy - self.base)
        a = self.decel / self.stops
        b = self.rest / self.quiet if self.offset else np.zeros(3)
        goal = u if not self.lag else self.us[self.lag-1]
        speed = (v + self.speed)/2 if self.smooth else v
        d = np.sign(speed) * (goal + b - q)
        x = -np.sign(speed) * np.clip(speed**2/(2*a) - d, 0, abs(speed))
        if self.velocity_only:
            x = -speed
        self.index = np.arange(3), (speed > 0).astype(int)
        gain = (self.cross/self.energy)[self.index]
        self.last, self.time, self.speed, self.small = q.copy(), stamp, v, small
        self.n += 1
        self.us[1] = self.us[0]
        self.us[0] = u
        self.x, self.base = x, base
        return dict(shift=x*gain, v=speed, d=d, pressure=x, a=a, b=b, gain=gain)


def forecast(draws, weights, previous, corrections):
    """Return median and estimated reversal probability from shifted samples."""
    base = quantile(draws, weights, .5)
    result = {}
    for name, shift in corrections.items():
        shifted = draws + shift
        event = (shifted * previous < 0) & (abs(shifted) >= 1.5)
        risk = (event * weights).sum(0) / weights.sum(0)
        result[name] = np.column_stack((base + shift, risk))
    return result
