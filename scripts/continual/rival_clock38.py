"""CL2038. A learned deadline for the waiting phase. Public observations only."""
from copy import deepcopy

import numpy as np


ROLES = ("carry", "frozen", "reset", "median", "reverse", "delayed")
# Prior scales in metres, seconds, m/s. Two independent standardized ridge fits.
BALL = np.array([.30, .55, .18, .7, 1., 1.])
SIGHT = np.array([.20, .17, .10, .5, .8, 1.])


def features(packet, forecast, elapsed):
    """Latest outgoing ball and the six public RGB forecast components."""
    if packet is None or forecast is None:
        return None
    ball = np.asarray(packet)
    hint = np.asarray(forecast)
    if ball.shape != (6,) or hint.shape != (6,) or not np.isfinite([ball, hint]).all():
        raise ValueError("invalid observation")
    if ball[4] <= .85:
        raise ValueError("expected outgoing ball")
    ahead = [0., .65, 1., 0., 3., -.5] if elapsed is not None else [0., -.9, 1., 0., 4., 1.]
    rgb = [0., 1., .45, 0., -3., .5]
    x = np.r_[1., (ball-ahead)/BALL, (hint-rgb)/SIGHT]
    return x if elapsed is None else np.r_[x, (elapsed-28)/7.]


class Clock:
    """Keep sufficient statistics, historical median and pre-update residuals."""
    def __init__(self, paid=False):
        self.gram = 2.*np.eye(14 if paid else 13)
        self.gram[0, 0] = .001
        self.rhs = np.zeros(len(self.gram))
        self.labels = []
        self.errors = []
        self.default = 16. if paid else 46.

    def read(self, x):
        median = float(np.median(self.labels)) if self.labels else self.default
        if x is None or len(self.labels) < 24:
            return median, median, 5.
        prediction = float(x @ np.linalg.solve(self.gram, self.rhs))
        spread = float(np.clip(np.quantile(self.errors[-128:], .75), 2., 8.))
        return max(1., prediction), median, spread

    def learn(self, x, forecast, actual):
        if x is not None:
            self.gram += np.outer(x, x)
            self.rhs += x*actual
        self.errors.append(abs(actual-forecast))
        self.labels.append(actual)


class Histories:
    """Carry learning across points, reset one comparator at each game boundary."""
    def __init__(self, prior):
        self.models = {k: deepcopy(prior) for k in ("carry", "frozen", "reset")}
        self.game = None

    def begin(self, game):
        if game != self.game:
            self.models["reset"] = deepcopy(self.models["frozen"])
            self.game = game

    def estimate(self, packet, guess, age=None):
        x = features(packet, guess, age)
        values = {k: m[int(age is not None)].read(x) for k, m in self.models.items()}
        pred, center, spread = values["carry"]
        _, base, width = values["frozen"]
        out = {k: (v, w) for k, (v, _, w) in values.items()}
        out.update(median=(base, width), reverse=(max(1., 2*center-pred), spread),
                   delayed=out["carry"])
        return x, out

    def close(self, records, first):
        for phase, (stamp, x, estimates) in enumerate(records):
            assert first >= stamp
            for role in ("carry", "reset"):
                self.models[role][phase].learn(x, estimates[role][0], first-stamp)


class Interval:
    """Read a new response up to and including the first visible inward packet."""
    def __init__(self, history, guess):
        self.history, self.guess = history, guess
        self.latest = None
        self.records = []
        self.first = None

    def observe(self, age, paid, packet):
        if self.first is not None:
            return
        if packet is not None and packet[4] > .85:
            self.latest = packet
        if age == 0:
            self.records.append((0, *self.history.estimate(self.latest, self.guess)))
        if paid and len(self.records) == 1:
            self.records.append((age, *self.history.estimate(self.latest, self.guess, age)))
        if len(self.records) == 2 and packet is not None and packet[4] < -.85:
            self.first = age
            self.history.close(self.records, age)

    def schedules(self):
        return {k: [(t, p[k][0], p[k][1]) for t, _, p in self.records] for k in ROLES}


def pulse(schedule, now, delay=0):
    """Broaden the ramp when the clock has been less reliable.

    Each estimate is usable only after its public stamp. Blend a receipt update
    with the earlier estimate in proportion to inverse squared absolute error.
    """
    seen = [(t+lead, width) for t, lead, width in schedule if t+delay <= now]
    if not seen:
        return 0.
    mass = sum(1./w**2 for _, w in seen)
    left = sum(a/w**2 for a, w in seen)/mass-now
    width = sum(1./w for _, w in seen)/mass
    up = min(1., max(0., (7.+width-left)/(6.+width)))
    down = min(1., max(0., (left+width+6.)/6.))
    z = min(up, down)
    return z*z*(3.-2.*z)


def proposals():
    """Shoulder, elbow and wrist pitch in units of .65 commanded reads."""
    return np.array([[0, 0, 0], [0, -3, 0], [0, -6, 0], [-3, -5, 0],
                     [-2, -4, 2], [0, 3, 0], [2, 4, 0], [2, 4, -2],
                     [-3, 0, 2], [3, 0, -2]], dtype=float)


def shift(schedule, now, role, change, step):
    amplitude = pulse(schedule, now, 6 if role == "delayed" else 0)
    return .65*step*np.r_[0., change, 0.]*amplitude
