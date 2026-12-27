"""CL1867. Direct pitch compensation from prior and current movement evidence."""
import numpy as np

from .body_surprise import HISTORY, Memory, receipt
from .body_practice_speed import charge, project
from .relative_inverse import bounded

ROLES = ("raw", "full", "frozen", "reset", "latest", "pooled", "erase",
         "wrong", "endpoint", "feedback")


def correction(request, previous, position, origin, reference, bias, balance):
    """A stationary request authorizes only the least possible braking increment."""
    raw = receipt(request)
    brake = bounded(np.zeros(3), position, previous, origin, 4)
    adjusted = raw + .5*(reference-position-np.clip(receipt(bias), -4., 4.))
    same_direction = np.sign(raw)*np.maximum(0., np.sign(raw)*adjusted)
    proposed = bounded(same_direction, position, previous, origin, 4)
    return project(proposed, brake, balance+charge(raw))


class Compensator:
    def __init__(self, initial, role="full"):
        if role not in ROLES:
            raise ValueError("Unexpected compensation rule")
        self.role = role
        mode = role if role in ("reset", "latest", "pooled") else "full"
        self.model = None if role in ("raw", "endpoint", "feedback") else Memory(initial, mode)
        self.endpoint = np.zeros(3)
        self.pending = False
        self.active = False

    def begin(self, u, q):
        """Preceding writes already completed. Do not fabricate a response at activation."""
        if self.active or not len(u) or q.shape != (len(u)+1, 3):
            raise ValueError("Expected completed preceding writes")
        self.position = np.zeros(3)
        self.reference = np.zeros(3)
        self.origin = u.sum(0)
        self.previous = u[-1].copy()
        self.q = q[-1].copy()
        self.balance = 0.
        self.active = True
        if self.model:
            self.model.begin()
            if self.role != "erase":
                for i, step in enumerate(u):
                    self.model.predict(step, active=False)
                    self.model.observe(q[i+1]-q[i])
            self.frozen = self.model.estimate()

    def disturbance(self):
        if self.role == "raw":
            return np.zeros(3)
        if self.role == "endpoint":
            return self.endpoint
        if self.role == "feedback":
            return self.q - self.origin - self.position
        w = self.frozen if self.role == "frozen" else self.model.estimate()
        return (-1. if self.role == "wrong" else 1.)*w[:, HISTORY:].sum(1)

    def act(self, request, *, holding=False):
        if not self.active or self.pending:
            raise RuntimeError("Expected one request after the preceding receipt")
        request = receipt(request)
        self.bias = self.disturbance()
        step = correction(request, self.previous, self.position, self.origin,
                          self.reference, self.bias, self.balance)
        if holding:
            # An already bounded reference can include its own braking write.
            # Stop on current public demand, regardless of reference motion.
            step = bounded(np.zeros(3), self.position, self.previous, self.origin, 4)
        self.balance += request@request-step@step
        self.reference += request
        self.position += step
        self.previous = step.copy()
        if self.model:
            self.model.predict(step)
        self.pending = True
        return step

    def receive(self, reading):
        if not self.pending:
            raise RuntimeError("Unexpected receipt")
        q = receipt(reading)
        if self.model:
            self.model.observe(q-self.q)
        self.q = q.copy()
        self.pending = False

    def end(self):
        if not self.active or self.pending:
            raise RuntimeError("Missing movement or final receipt")
        if self.model:
            self.model.finish()
        self.endpoint = self.q - self.origin - self.position
        self.active = False
