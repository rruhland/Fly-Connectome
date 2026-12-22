"""Select a response family from acknowledged small reversals and encoders."""
import numpy as np

from .bounce_probe import examples
from .bounce_servo import AXES


class Reversal:
    """Simultaneously predict relative displacement under alternative responses."""
    def __init__(self):
        self.acceleration = np.repeat([44.,879.],2)
        self.speed = np.tile([10.,35.],2)
        self.position = np.zeros(4)
        self.velocity = np.zeros(4)
        self.hist = np.zeros((4,4))
        self.cost = np.zeros_like(self.hist)
        self.n = 0

    def forecast(self, target, dt):
        # Four subintervals. Brake using continuous stopping distance, without
        # observing future measurements or the servo's profile settings.
        h = dt/4
        a = self.acceleration
        for _ in range(4):
            d = target-self.position
            goal = np.sign(d)*np.minimum(self.speed,np.sqrt(2*a*abs(d)))
            self.velocity += np.clip(goal-self.velocity,-a*h,a*h)
            self.position += h*self.velocity
        self.hist[:,1:] = self.hist[:,:-1].copy()
        self.hist[:,0] = self.position
        return self.hist.copy()

    def update(self, measured):
        self.cost += abs(self.hist-measured)
        self.n += 1

    def choices(self):
        # Best member within each family, and the overall prequential selection.
        cost = self.cost.reshape(2,-1)
        first, second = cost.argmin(axis=1)
        return [int(first), int(second)+8, int(self.cost.argmin())]


def match(data):
    """Local diagnostics for a single probe, independent of the bus or simulator."""
    axis = AXES.index(data["axis"])
    rows = data["exchanges"]
    if len(rows)<30 or data.get("failure") or any(r["late"] for r in rows):
        return dict(status="incomplete")
    if sum(1 for _ in examples(rows)) != len(rows)-1:
        return dict(status="discontinuity")
    q = np.array([r["q"][axis] for r in rows])
    ref = np.array([r["issued"][axis] for r in rows[:-1]])
    measured = np.rad2deg(q-q[0])
    commanded = np.rad2deg(ref-rows[0]["ref"][axis])
    n = int(.7*len(ref))
    family = Reversal()
    errors = []
    for i,(target,actual) in enumerate(zip(commanded,measured[1:])):
        if i == n:
            frozen = family.choices()
            early = family.cost.ravel()[frozen[:2]]/n
            span = float(np.ptp(measured[:n+1]))
        # Use the nominal command period for the upcoming exchange. The
        # following timestamp is used only for rejecting gaps in examples().
        estimates = family.forecast(target,1/30).ravel()
        if i >= n:
            errors.append(abs(np.r_[estimates[frozen],estimates[family.choices()[2]],0.]-actual))
        family.update(actual)
    label = ("gradual","responsive")[int(early.argmin())]
    if span < .5 or abs(early[0]-early[1]) < .08 or early.min() > .30:
        label = "unresolved"
    labels = ("gradual","responsive","frozen","online","stationary")
    return dict(status=label, train_pairs=n, test_pairs=len(errors), span_deg=round(span,3),
                early_mae_deg=dict(zip(labels[:2],early.round(4).tolist())),
                test_mae_deg=dict(zip(labels,np.mean(errors,axis=0).round(4).tolist())))
