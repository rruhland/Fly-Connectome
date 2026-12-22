"""Select a response family from acknowledged small reversals and encoders."""
import numpy as np

from .bounce_probe import examples
from .bounce_servo import AXES


def kinematics(rows, axis):
    """Descriptive centered fits from encoders only. Never used for control."""
    fits = []
    for i in range(2,len(rows)-2):
        window = rows[i-2:i+3]
        t = np.array([r["sampled"] for r in window],float)
        q = np.rad2deg([r["q"][axis] for r in window])
        if (not np.isfinite([t,q]).all() or np.any(np.diff(t)<.016)
                or np.any(np.diff(t)>.055)):
            continue
        t -= t[2]
        basis = np.column_stack([np.ones(5), t, .5*t*t])
        _,speed,acceleration = np.linalg.lstsq(basis,q,rcond=None)[0]
        fits.append([abs(speed),abs(acceleration),t[-1]-t[0]])
    if not fits:
        return None
    speed,accel,duration = np.asarray(fits).T
    return dict(windows=len(fits), span_ms_median=round(float(np.median(duration)*1000),2),
                abs_speed_deg_s_p95=round(float(np.percentile(speed,95)),2),
                abs_accel_deg_s2_p95=round(float(np.percentile(accel,95)),2))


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
