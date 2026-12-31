"""CL2034. Public encoder memory for a forearm still withdrawing after demand changes."""
from dataclasses import dataclass

import numpy as np

HORIZON = 6
ROLES = ("stock", "carry", "frozen", "reset", "constant", "wrong", "elbow")


def tick(f):
    return int(np.clip(round(60 * f[2]) - 9, 4, 35))


def inputs(q, ref, old_q, old_ref):
    """The scalar response target uses only subsequent encoders."""
    gap = (q[2] - ref[2]) / .4
    speed = (q[2] - old_q[2]) / .12
    rate = (ref[2] - old_ref[2]) / .12
    room = (q[2] + 1.65) / .5
    return np.clip([1., gap, speed, rate, room, max(0., gap), max(0., -speed),
                    max(0., min(gap, room)), gap * speed], -2., 2.)


def excursion(q):
    if len(q) != HORIZON + 1:
        raise ValueError("Incomplete encoder window")
    return float(np.maximum(0., -np.diff(np.asarray(q)[:, 2])).sum())


class Memory:
    def __init__(self, original=None):
        self.gram = np.eye(9) * .75 if original is None else original.gram.copy()
        self.rhs = np.zeros(9) if original is None else original.rhs.copy()
        self.n = 0 if original is None else original.n

    def read(self, x):
        return float(np.clip(x @ np.linalg.solve(self.gram, self.rhs), 0., .55))

    def write(self, x, y):
        self.gram += np.outer(x, x)
        self.rhs += x * y
        self.n += 1


def observe(track, k):
    if len(track) <= k:
        return None
    _, _, q, ref = track[k]
    _, _, old_q, old_ref = track[k-2]
    return inputs(q, ref, old_q, old_ref)


def target(track, k):
    if len(track) <= k + HORIZON:
        return None
    return excursion([o[2] for o in track[k:k+HORIZON+1]])


def fit(games):
    prior = Memory()
    for g in games:
        offset = 0
        for p in g["points"]:
            end = offset + len(p["obs"])
            for r in g["requests"]:
                if not offset <= r["tick"] < end:
                    continue
                track = p["obs"][r["tick"]-offset:]
                k = tick(r["choice"]["f"])
                y = target(track, k)
                if y is not None:
                    prior.write(observe(track, k), y)
            offset = end
    return prior


def demand(f, packet, x):
    """Limit a change to an inward track, loaded elbow and a low forecast rise."""
    if packet is None or packet[4] >= -.85 or packet[1] < -1.46:
        return 0.
    return float(np.clip((.4*x[1]-.18)/.22, 0., 1.) * np.clip((1.-f[5])/.5, 0., 1.))


def strength(demand, predicted):
    return float(demand * np.clip((predicted - .18) / .14, 0., 1.))


class Histories:
    """One-step predictions on archived public observation sequences, then update."""
    def __init__(self, prior):
        self.frozen = prior
        self.carry = Memory(prior)
        self.cold = Memory()
        self.previous = np.zeros(9)
        self.game = None

    def sample(self, game, f, track, now):
        if game != self.game:
            self.reset = Memory(self.frozen)
            self.game = game
        k = tick(f)
        x = observe(track, k)
        if x is None:
            return None
        p = {key: getattr(self, key).read(x) for key in ("carry", "frozen", "reset", "cold")}
        p.update(wrong=self.carry.read(self.previous), velocity=max(0., -x[2]*.06*HORIZON))
        gate = demand(f, track[k][1], x)
        w = {name: strength(gate, p[name]) for name in ("carry", "frozen", "reset", "wrong")}
        w.update(stock=0., elbow=w["carry"], constant=gate)
        y = target(track, k)
        sample = dict(tick=k, time=now+k, x=x.tolist(), prediction=p, strength=w, target=y,
                      history=self.carry.n)
        self.previous = x
        if y is not None:
            for m in (self.carry, self.cold, self.reset):
                m.write(x, y)
        return sample


def probes():
    rng = np.random.default_rng(203401)
    # Include the unchanged movement and single-axis releases as controls.
    bare = np.zeros((3, 5))
    bare[:, 2] = [.22, .44, .66]
    mixed = rng.uniform(-1., 1., (48, 5)) * [.10, .12, .25, .15, .10]
    mixed[:, 2] += .39
    return np.vstack([np.zeros(5), bare, mixed])


# Smoothly advance and then remove a reference offset using a rate residual.
PULSE = np.sin(np.pi * (np.arange(8) + .5) / 8)**2
SHAPE = np.r_[PULSE, np.zeros(5), -PULSE]


def command(original, k, start, change, side):
    relative = k - start
    if relative < 0 or relative >= len(SHAPE) or not np.any(change):
        return original
    delta = np.array([side, 1., 1., 1., side]) * change * SHAPE[relative]
    return np.clip(original + delta, -.8, .8)
