"""Stop-conditioned displacement from the unobserved part of a learned response."""
import numpy as np

from .body_practice import rate
from .body_practice_speed import Limited

# Row k predicts the (k+1)th interval after the response to today's write.
INDEX = np.minimum(np.add.outer(np.arange(1, 9), np.arange(8)), 8)


def minimum(step):
    return np.sign(step) * np.maximum(0., abs(step)-4.)


def pending(kernel, taps):
    """Signed displacement after this interval under mandatory braking."""
    gain = kernel.sum(axis=1)
    return ((gain[:, None] - kernel.cumsum(1)) * taps).sum(1) + minimum(taps[:, 0])*gain


def trim(kernel, taps, raw, brake, moving):
    """Decrement a proposed rate only when it adds to excess pending motion."""
    step = taps[:, 0]
    allowance = np.max(abs(pending(kernel, raw)))
    excess = np.sign(step)*pending(kernel, taps) - allowance
    reduction = np.maximum(0., np.floor(excess/kernel.sum(1) + .5))
    available = np.maximum(0., abs(step) - abs(brake))
    return np.sign(step) * np.where(moving, np.minimum(reduction, available), 0.)


def monitor(kernels, taps, brake):
    """Forecast absolute travel by axis, including a single expected braking step.

    kernels is model × joint × lag. The current write is column zero of taps.
    Observations after that write are not required.
    """
    if (np.ndim(kernels) != 3 or np.shape(kernels)[1:] != (3, 8)
            or np.shape(taps) != (3, 8) or np.shape(brake) != (3,)
            or not all(np.isfinite(x).all() for x in (kernels, taps, brake))):
        raise ValueError("Expected finite three-axis impulses, increments and brake")
    padded = np.zeros((*kernels.shape[:2], 9))
    padded[:, :, :8] = kernels
    increments = np.einsum("majk,ak->maj", padded[:, :, INDEX], taps)
    increments += kernels * brake[None, :, None]
    return abs(increments).sum(2)


class Horizon(Limited):
    """Estimate pending travel relative to a parallel raw stream on this body."""

    def __init__(self, library, goal, role="full"):
        mode = "full" if role in ("cl1854", "nominal_trim", "wrong_trim") else role
        super().__init__(library, goal, mode, immediate=False)
        self.variant = role
        self.goal = np.array(goal)

    def reset(self, prepared):
        super().reset(prepared)
        self.raw_taps = np.zeros((3, 8))
        self.forecasts = []
        self.corrections = []

    def act(self, q, request):
        brake = minimum(self.previous)
        proposal = super().act(q, request)
        self.raw_taps[:, 1:] = self.raw_taps[:, :-1].copy()
        self.raw_taps[:, 0] = self.raw_rate
        kernel = self.impulse
        if self.variant == "nominal_trim":
            kernel = self.goal
        elif self.variant == "wrong_trim":
            kernel = np.roll(kernel, 1, axis=0)
        correction = np.zeros(3)
        if self.variant != "cl1854" and self.moving.any():
            correction = trim(kernel, self.model.x, self.raw_taps, brake, self.moving)
        step = proposal - correction
        self.balance += proposal @ proposal - step @ step
        self.position -= correction
        self.previous = step.copy()
        self.model.x[:, 0] = step
        self.model.pred = np.einsum("jab,jb->ja", self.model.models, self.model.x)
        self.corrections.append(correction)
        if self.variant in ("full", "cl1854"):
            # The monitor has no influence on this or any subsequent action.
            ratio = np.clip(self.goal_gain / self.impulse.sum(1), .85, 1.2)
            hold = rate(ratio*self.reference, np.zeros(3), self.position,
                        self.previous, np.zeros(3), self.moving)
            family = np.stack([self.impulse, self.goal, self.average])
            self.forecasts.append(monitor(family, self.model.x, hold))
        return step
