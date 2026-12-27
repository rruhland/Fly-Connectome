"""CL1936. One shared compensating readout of the CL1928 latent arm."""
import numpy as np

from . import split_load
from .body_surprise import receipt
from .body_surprise_action import Compensator

ORIGINAL = np.array([.5, .5, 0., 0., 0., 0.])


def move(weights, raw, last_raw, previous, before, position, origin, reference, bias, balance,
         holding=False):
    """Vectorize the same request map over independent simulated actors in practice."""
    def capacity(room):
        return np.minimum(8., np.minimum(room, np.floor((room+4.)*.5)))

    low = np.maximum(previous-4., -capacity(34.+np.minimum(position, origin+position)))
    high = np.minimum(previous+4., capacity(34.-np.maximum(position, origin+position)))
    brake = np.clip(0., low, high)
    if holding:
        return brake
    a, b, c, d, e, f = np.moveaxis(weights, -1, 0)
    gap = reference-position
    load = np.clip(bias, -4., 4.)
    gate = np.minimum(1., abs(gap)+abs(load))
    want = (raw+a*gap-b*load
            +gate*(c*(previous-raw)+d*(previous-before)+e*raw+f*(raw-last_raw)))
    direction = np.sign(raw)
    v = np.clip(np.floor(direction*np.maximum(0., direction*want)+.5), low, high)

    def charge(x):
        return np.sum(x*x+np.maximum(0., abs(x)-4.)**2, axis=-1)

    left = balance+charge(raw)
    # Same discrete projection as CL1854 including its tie-breaking convention.
    while np.any(over := (charge(v) > left)):
        available = np.where(abs(v) > abs(brake), abs(v), 0.)
        if np.any(over & (available.max(axis=-1) == 0.)):
            raise ValueError("Infeasible braking budget")
        which = np.argmax(available, axis=-1)[..., None]
        v -= np.sign(v)*((which == np.arange(3)) & over[..., None])
    return v


class Arm(Compensator):
    """Each movement shares one arm posterior regardless of which task is active."""

    def __init__(self, prior, weights, role):
        if role not in ("full", "reset", "latest", "frozen", "wrong", "silent"):
            raise ValueError(role)
        super().__init__(prior, role if role in ("wrong", "frozen") else "full")
        mode = role if role in ("reset", "latest") else "full"
        self.model = split_load.JointMemory(prior, mode)
        self.weights = np.asarray(weights, float)
        if self.weights.shape != (6,) or not np.isfinite(self.weights).all():
            raise ValueError("Expected six finite coefficients")
        self.silent = role == "silent"

    def begin(self, u, q):
        super().begin(u, q)
        self.before = u[-2].copy()
        self.last_raw = u[-1].copy()

    def act(self, request, *, holding=False):
        if not self.active or self.pending:
            raise RuntimeError("Need a receipt before a further write")
        raw = receipt(request)
        self.bias = np.zeros(3) if self.silent else self.disturbance()
        step = move(self.weights, raw, self.last_raw, self.previous, self.before,
                    self.position, self.origin, self.reference, self.bias, self.balance, holding)
        self.balance += raw@raw-step@step
        self.reference += raw
        self.position += step
        self.before, self.previous, self.last_raw = self.previous, step.copy(), raw.copy()
        self.model.predict(step)
        self.pending = True
        return step


class Forecast:
    """Learn active-age residuals without modifying the latent arm's response update."""

    def __init__(self):
        self.cov = np.tile(np.eye(10), (8, 3, 1, 1))
        self.mean = np.zeros((8, 3, 10))
        self.pending = False

    def predict(self, model, step):
        if self.pending:
            raise RuntimeError("Previous prediction outstanding")
        prior = model.x.copy()
        self.age = model.age
        level = model.predict(step)
        dx = model.x-prior
        self.delta = np.sum(dx*model.estimate(), axis=1)
        self.features = np.column_stack([np.ones(3), self.delta*.25, dx[:, :8]/8.])
        self.out = self.delta.copy()
        if self.age < 8:
            self.out += np.sum(self.mean[self.age]*self.features, axis=1)
        self.pending = True
        return dict(level=level, change=self.delta.copy(), corrected=self.out.copy())

    def observe(self, model, change):
        if not self.pending:
            raise RuntimeError("Need a causal prediction before learning")
        y = receipt(change)
        model.observe(y)
        if self.age < 8:
            x, p = self.features, self.cov[self.age]
            px = np.einsum("bij,bj->bi", p, x)
            gain = px/(1.+np.sum(x*px, axis=1, keepdims=True))
            self.mean[self.age] += gain*(y-self.out)[:, None]
            p -= gain[:, :, None]*px[:, None, :]
        self.pending = False
