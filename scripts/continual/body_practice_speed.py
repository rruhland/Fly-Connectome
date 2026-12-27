"""Bound cumulative squared issued speed plus one necessary brake read."""
import numpy as np

from .body_practice import Controller
from .relative_inverse import bounded


def charge(v):
    """Current and mandatory next-read squared speed in count units."""
    x = np.abs(v)
    return np.sum(x*x + np.maximum(0., x-4.)**2, axis=-1)


def project(step, brake, allowance):
    """Reduce a feasible integer write toward mandatory braking, never past it."""
    if not np.isfinite(allowance) or charge(brake) > allowance:
        raise ValueError("Missing braking allowance")
    step = np.array(step, float)
    while charge(step) > allowance:
        reducible = np.abs(step) > np.abs(brake)
        if not reducible.any():
            raise ValueError("No feasible reduction")
        k = np.argmax(np.where(reducible, abs(step), 0.))
        step[k] -= np.sign(step[k])
    return step


class Limited(Controller):
    """The raw reference is bounded online, independently of the acted command."""

    def __init__(self, library, goal, role="full", immediate=True, limit=True):
        super().__init__(library, goal, role)
        self.immediate = immediate
        self.limit = limit

    def reset(self, prepared):
        super().reset(prepared)
        self.raw_rate = np.zeros(3)
        self.raw_position = np.zeros(3)
        self.balance = 0.

    def act(self, q, request):
        origin = np.zeros(3)
        self.raw_rate = bounded(request, self.raw_position, self.raw_rate, origin, 4)
        self.raw_position += self.raw_rate
        brake = bounded(origin, self.position, self.previous, origin, 4)
        proposal = super().act(q, request)
        step = np.where(np.asarray(request) == 0., brake, proposal) if self.immediate else proposal
        if self.limit:
            step = project(step, brake, self.balance + charge(self.raw_rate))
        self.balance += self.raw_rate @ self.raw_rate - step @ step
        # The current write is still pending. Replace it before any receipt.
        self.position += step - proposal
        self.previous = step.copy()
        self.model.x[:, 0] = step
        self.model.pred = np.einsum("jab,jb->ja", self.model.models, self.model.x)
        return step
