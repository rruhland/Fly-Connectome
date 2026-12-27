"""CL1904. Time a moving camera observation using the horizontal face center.

Only public, already available camera positions and three pitch encoders enter
the observer. Times in seconds, observed pitch angles in degrees.
"""
from dataclasses import dataclass, field
from statistics import median

import numpy as np

from . import blade_reaction_score as cue, blade_reaction_age as vertical
from .depth_practice import target

PRIOR = .055
RULES = ("40", "55", "carry", "current", "latest", "first", "prior", "reverse", "vertical")


def centerline(views, readings, reverse=False):
    """Remove occluded samples and interpolate only inside the available clock."""
    prior, start = [], None
    for v in views:
        if v["gate"]["verified"]:
            start = v["gate"]["read"]
            break
        if len(prior) < 5:
            if v["face"] and v["ball"]:
                prior.append(v["ball"][2])
            else:
                prior.clear()
    if start is None or len(prior) < 5 or len(readings) < 2:
        return
    t, q = zip(*readings, strict=True)
    if any(a >= b for a, b in zip(t, t[1:])):
        raise ValueError("Out-of-order encoder")
    radius = median(prior)
    clean = []
    for v in views:
        g, b, f = v["gate"], v["ball"], v["face"]
        if not g["stamp"] <= g["read"] <= t[-1]+1e-9:
            raise ValueError("Unreceived frame")
        if g["read"] < start-.150 or g["stamp"] < t[0]+.103 or f is None:
            continue
        if b and abs(b[1]-f[1]) < 3.8*radius:
            continue
        if not 45 < f[2] < 178:
            continue
        clean.append((g["stamp"], f[0], f[2]))
    if len(clean) < 5:
        return
    stamp, x, major = np.asarray(clean).T
    if np.any(np.diff(stamp) <= 0):
        raise ValueError("Out-of-order camera")
    position = target(q)[:, 0]
    direction = -1. if reverse else 1.
    return np.array(t), direction*(position-position[0]), stamp, (x-x[0])*76./np.median(major)


def align(data, prior=PRIOR):
    """Robust local alignment. No lag search, noncausal lookahead or rollout."""
    if data is None:
        return dict(age=prior, samples=0, span=0., fitted=False)
    ticks, depth, stamp, obs = data
    delay = prior
    y = np.interp(stamp-delay, ticks, depth)
    span = np.ptp(y)
    out = dict(age=prior, samples=len(stamp), span=span, fitted=False)
    if span < 1.:
        return out
    offset, scale = np.median(obs-y), 1.
    penalty = np.diag([0., (.45/.15)**2, (.45/.025)**2])
    for _ in range(2):
        clock = stamp-delay
        y = np.interp(clock, ticks, depth)
        slope = (np.interp(clock-.008, ticks, depth)-np.interp(clock+.008, ticks, depth))/.016
        resid = obs-offset-scale*y
        jac = np.column_stack([np.ones_like(y), y, scale*slope])
        score = jac.T/np.maximum(1., np.abs(resid))
        rhs = score@resid-penalty@np.array([0., scale-1., delay-prior])
        a, b, c = np.linalg.solve(score@jac+penalty, rhs)
        offset += a
        scale = np.clip(scale+b, .5, 1.5)
        delay = np.clip(delay+c, .015, .095)
    return dict(out, age=delay, scale=scale, fitted=True)


@dataclass
class Clock:
    """Separate history per observed sensor stream."""
    lessons: list = field(default_factory=list)
    vertical_sum: np.ndarray = field(default_factory=lambda:np.zeros(2))

    def read(self, views, readings):
        data = centerline(views, readings)
        prior = float(np.mean(self.lessons)) if self.lessons else PRIOR
        estimates = {"40":.040, "55":PRIOR, "prior":prior,
                     "vertical":vertical.seconds(self.vertical_sum)}
        diagnostic = align(data, prior)
        estimates["carry"] = diagnostic["age"]
        estimates["current"] = align(data)["age"]
        estimates["first"] = align(data, self.lessons[0] if self.lessons else PRIOR)["age"]
        estimates["latest"] = align(data, self.lessons[-1] if self.lessons else PRIOR)["age"]
        estimates["reverse"] = align(centerline(views, readings, True), prior)["age"]
        offsets = {k:lambda x,lag=lag:x-lag for k,lag in estimates.items()}
        observed = cue.observe(views, readings, offsets)
        if observed is None:
            return
        return dict(diagnostic=diagnostic, offsets=estimates, at=readings[-1][0],
                    residual={k:observed["estimate"][k] for k in RULES}, confirmed=observed["time"])

    def learn(self, views, readings):
        result = align(centerline(views, readings))
        if result["fitted"]:
            self.lessons.append(result["age"])
        self.vertical_sum += vertical.lesson(views, readings)
        return result
