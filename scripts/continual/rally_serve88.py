"""CL2088. Estimate movement demand from the earliest usable public observation."""
from dataclasses import dataclass
import numpy as np

from . import rival_open_live as prior
from . import free_intercept as practice


@dataclass
class Skill:
    speed: np.ndarray
    lag: np.ndarray
    correction: np.ndarray
    mode: np.ndarray


def learn(games, direction):
    """Use public early servo travel under the existing opening motor."""
    travel = []
    for g in games:
        for p in g["points"]:
            if not p["offers"]:
                continue
            t = next(i for i,u in enumerate(p["actions"]) if np.any(u))
            q = np.array([o[2][:5] for o in p["obs"][t:t+5]])
            r = np.array([o[3][:5] for o in p["obs"][t:t+5]])
            travel.append(abs(q[4]-q[0])/(.0001+abs(r[4]-r[0])))
    lag = np.clip(np.median(travel,axis=0), .45, 1.)
    return Skill(practice.speeds(games), lag, direction, np.zeros(11))


def leading(bank, home, skill, x):
    if x is None or x[4] >= -1.85 or not .10 < x[1] < .94:
        return None
    try:
        f = prior.motor.arrival_clock.flight(x)[0]
    except ValueError:
        return None
    if not (.86 < f[1] < 1.25 and .32 < f[2] < .76 and abs(f[0]) < .46):
        return None
    z = prior.motor.code(None, bank, home, f, home, "rear")
    wait = max(0., 60.*(x[1]-.14)/-x[4])
    effective = max(8., 60.*f[2]-wait-1.)
    ratio = abs(z[:5]-home)/(effective*skill.speed)
    if max(ratio) <= 2./3.:
        return None
    return z, f, wait, max(ratio)


def launch(start, home, limits, skill):
    """The shorter the early view, the more urgent the initial travel."""
    z, _, wait, _ = start
    step = limits[0]
    k = np.arange(46)[:, None]
    # Preserve the direction of the retrieved joint movement while recovering
    # the first four steps of measured tracking error.
    travel = (z[:5]-home)/max(6., z[10]-4.5)
    rush = np.exp(-wait/4.)
    scale = (1.+rush*np.exp(-k/4.))/(skill.lag+(1.-skill.lag)*np.minimum(1., k/4.))
    return np.clip(scale*travel/step, -.8,.8)


def join(tape, last):
    """Spread one rate mismatch across four writes with zero signed area."""
    candidate = tape.copy()
    difference = last-candidate[0]
    response = np.array([.67,.20,-.33,-.34,-.20])
    candidate[:len(response)] += response[:,None]*difference
    return np.clip(candidate, -.8,.8)


def finish(bank, home, limits, skill, f, q, ref, last):
    z = prior.motor.code(None, bank, home, f, ref, "rear")
    z = prior.lattice.transform(f, z, skill.correction)
    # Demand is relative to the measured arm at commitment and includes all axes.
    required = abs(z[:5]-q)/np.maximum((z[10]-1.)*skill.speed, .08)
    reserve = float(np.clip((required.max()-.50)/.45, 0., 1.))
    z = prior.lattice.transform(f, z, reserve*skill.mode)
    u = prior.motor.posture_reserve.approach(z, ref, limits, lag=1.5)
    return join(u, last), reserve


class Opening:
    def __init__(self, bank, limits, skill, *, suppress=False):
        self.bank, self.limits, self.skill = bank, limits, skill
        self.home = self.onset = self.cue = self.tape = self.start = None
        self.k = 0
        self.suppress = suppress
        self.last = np.zeros(5)
        self.finished = False
        self.reserve = None

    def issue(self, x, q, ref, forecast=None, recovering=False):
        if self.finished:
            return None
        if self.home is None:
            self.home = np.array(ref[:5])
        t = self.k
        self.k += 1
        if recovering or (forecast is not None and self.onset is None):
            self.finished = True
            return None
        if self.onset is None:
            self.start = leading(self.bank, self.home, self.skill, x)
            if self.start is None:
                return None
            self.onset = t
            self.tape = launch(self.start, self.home, self.limits, self.skill)
            if self.suppress:
                self.tape *= 0.
        if forecast is not None:
            self.cue = t
            self.tape, self.reserve = finish(self.bank, self.home, self.limits, self.skill,
                np.array(forecast), np.array(q[:5]), np.array(ref[:5]), self.last)
        j = t-(self.cue if self.cue is not None else self.onset)
        self.last = self.tape[j] if j < len(self.tape) else np.zeros(5)
        return self.last
