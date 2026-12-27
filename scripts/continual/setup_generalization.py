"""CL1889. Camera drift prediction at activation using completed public flights."""
from dataclasses import dataclass, field
from math import dist, exp, isfinite, sqrt, tanh

import numpy as np

from . import depth_practice as skill

SIGMA = 65.
PRIOR = 180.
HAZARD = .20
ACTORS = ("base", "carry", "reset", "reverse", "pooled", "latest", "no_fall", "frozen",
          "positive", "negative", "wrist", "body", "stationary", "wrong")


@dataclass(frozen=True)
class Key:
    wrist: tuple = ()
    response: tuple = ()

    def __post_init__(self):
        if (len(self.wrist) not in (0, 6) or len(self.response) not in (0, 3)
                or not all(map(isfinite, (*self.wrist, *self.response)))):
            raise ValueError("Invalid Ready description")

    def match(self, other):
        return (len(self.wrist) == len(other.wrist) and dist(self.wrist, other.wrist) <= 1.,
                len(self.response) == len(other.response) and dist(self.response, other.response) <= .18)


def descent(points):
    """Input points are (relative read ms, host ms, signed position in held radii)."""
    recent = []
    for read, stamp, x in points:
        if read > 0:
            break
        if not stamp <= read or recent and stamp <= recent[-1][0]:
            raise ValueError("Invalid delivery order")
        if x is not None:
            recent.append((stamp, x))
    if not recent:
        return None, 0.
    t, x = recent[-1]
    if len(recent) < 2 or t-recent[-2][0] > 85.:
        return 20.*x, 0.
    u, y = recent[-2]
    speed = 20000.*(x-y)/(t-u)
    return 20.*x, .45*float(np.clip(speed, -150., 150.))


def velocity(a, b, until, encoders, age=40):
    """Relative frame coordinates plus encoder-projected blade change. No extrapolation."""
    if b[0] <= a[0] or b[0] > until:
        raise ValueError("Invalid observed interval")
    rows = [(t, q) for t, q in encoders if t <= until]
    if len(rows) < 2:
        return None
    ts, qs = zip(*rows, strict=True)
    if not np.all(np.diff(ts) > 0):
        raise ValueError("Invalid encoder order")
    if ts[0] > a[0]-age or ts[-1] < b[0]-age:
        return None
    height = skill.target(np.array(qs))[:, 0]
    start, stop = np.interp([a[0]-age, b[0]-age], ts, height)
    return (20.*(b[1]-a[1])+stop-start)*1000./(b[0]-a[0])


def mixture(values, hazard=HAZARD):
    """Exact finite run-length posterior for a scalar normal mean, in mm/s."""
    if not 0 <= hazard <= 1 or not all(map(isfinite, values)):
        raise ValueError("Invalid change model")
    prior = (1., 0., PRIOR**2)
    posterior = [prior]
    for y in values[-8:]:
        candidates = [(p*(1-hazard), x, v) for p, x, v in posterior]
        candidates.append((hazard, 0., PRIOR**2))
        updated = []
        for weight, x, v in candidates:
            s = v+SIGMA**2
            probability = weight*exp(-.5*(y-x)**2/s)/sqrt(s)
            gain = v/s
            updated.append((probability, x+gain*(y-x), v*(1.-gain)))
        norm = sum(p for p, _, _ in updated)
        posterior = [(p/norm, x, v) for p, x, v in updated if p]
    mean = sum(p*x for p, x, _ in posterior)
    variance = sum(p*(v+(x-mean)**2) for p, x, v in posterior)
    return mean, variance


@dataclass
class Memory:
    history: list = field(default_factory=list)

    def predict(self, key, points):
        x, fall = descent(points)
        local, wrist, body, other, pooled, raw = [], [], [], [], [], []
        for previous, incoming, observed in self.history:
            w, b = key.match(previous)
            error = observed-incoming
            pooled.append(error)
            (local if w and b else other).append(error)
            if w and b:
                raw.append(observed)
            if w:
                wrist.append(error)
            if b:
                body.append(error)
        mean, var = mixture(local)
        # Freeze the first available lesson for the entire session.
        speed = dict(carry=fall+mean, reset=fall, zero=0., pooled=fall+mixture(pooled)[0],
                     latest=self.history[-1][-1] if self.history else 0.,
                     last_residual=fall+(pooled[-1] if pooled else 0.),
                     frozen=fall+mixture(pooled[:1])[0], stationary=fall+mixture(local, 0.)[0],
                     reverse=fall-mean, wrong=fall+mixture(other)[0], no_fall=mixture(raw)[0],
                     wrist=fall+mixture(wrist)[0], body=fall+mixture(body)[0],
                     positive=175., negative=-175.)
        return dict(position=x, speed=speed, forecast_var=var+SIGMA**2,
                    matches=len(local), lessons=len(pooled))

    def learn(self, key, forecast, observed):
        if observed is not None:
            if not isfinite(observed):
                raise ValueError("Invalid lesson")
            self.history.append((key, forecast["speed"]["reset"], float(observed)))


def revise(forecast, observed, span):
    """After first low confirmation only. Do not carry this provisional update."""
    if observed is None:
        return None
    variance = forecast["forecast_var"]
    confidence = variance/(variance+(100.*32./span)**2)
    return dict(early=observed, carry=forecast["speed"]["carry"]*(1.-confidence)+confidence*observed,
                activation=forecast["speed"]["carry"], weight=confidence)


def requests(x, w, forecast):
    """CL1881 rate readout on the standard control clock. No future images or contacts."""
    if forecast is None or forecast["position"] is None or not len(x):
        return np.repeat(x[None], len(ACTORS), axis=0)
    basis = skill.dose(np.arange(len(x))/7.)
    amplitudes = [0. if k == "base" else
                  tanh((forecast["position"]+.22*forecast["speed"][k])/40.) for k in ACTORS]
    return skill.apply(x, 0, basis, np.asarray(amplitudes)[:, None, None]*w, 1)
