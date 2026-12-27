"""Causal pitch tracking from relative encoder counts and current requests."""
import numpy as np

from .ready_posterior import Prepared, evidence
from .relative_inverse import bounded

ROLES = ("full", "timing_only", "gain_only", "no_endpoint", "reset", "latest",
         "erase", "frozen", "fixed", "narrow", "generic", "wrong")


def moments(response):
    """Static gain and delay in samples for each finite impulse response."""
    total = response.sum(axis=1)
    if not np.isfinite(response).all() or np.any(total <= 0):
        raise ValueError("Expected positive travel gains")
    return total, (response @ np.arange(8)) / total


def rate(target, lead, position, previous, request, moving):
    """Blend motion and target errors. Permit one strictly bounded braking read."""
    residual = target - position
    blend = (residual + lead + request + .4 * previous) / 2.4
    active = np.sign(request) * np.maximum(0., np.sign(request) * blend)
    brake = np.sign(previous) * np.clip(
        np.sign(previous) * residual, 0., np.minimum(4., np.abs(previous)))
    want = np.where(request != 0, active, np.where(moving, brake, 0.))
    return bounded(want, position, previous, np.zeros(3), 4)


class Controller:
    """No body identity, task IDs or upcoming requests. One instance per history."""

    def __init__(self, library, goal, role="full"):
        if role not in ROLES:
            raise ValueError("Unknown comparison")
        self.role = role
        mode = {"reset": "single", "latest": "last", "erase": "erase"}.get(role, "full")
        self.model = Prepared(library, mode)
        self.average = library.mean(axis=0)
        self.goal_gain, self.goal_delay = moments(goal)
        self.endpoints = []

    def _support(self):
        """Split CL1850's history mass among its earlier movement posteriors."""
        n = len(self.endpoints)
        weights = np.zeros(n)
        if not n or self.role in ("reset", "no_endpoint", "fixed"):
            return weights
        prior = np.zeros(n) if self.role == "latest" else np.full(n, .3 / n)
        prior[-1] += .7 if self.role == "latest" else .4
        if self.role == "erase":
            return prior
        w = evidence(self.model.models, *self.model.preparation)
        new = np.prod((self.model.uniform * w).sum(-1))
        support = prior * np.prod((np.asarray(self.model.bank) * w).sum(-1), axis=1)
        return support / (.3 * new + support.sum())

    def reset(self, prepared):
        self.model.preparation = prepared
        self.model.start()
        self.weight = self._support()
        self.xy = np.zeros(3)
        self.xx = np.zeros(3)
        for w, (u, q) in zip(self.weight, self.endpoints, strict=True):
            self.xy += w * u * q
            self.xx += w * u * u
        self.position = np.zeros(3)
        self.reference = np.zeros(3)
        self.previous = np.zeros(3)
        self.moving = np.zeros(3, dtype=bool)
        self.opening = self._response()

    def _response(self):
        return np.einsum("ab,abk->ak", self.model.p, self.model.models)

    def _estimate(self):
        if self.role == "fixed":
            response = self.average
        elif self.role == "frozen":
            response = self.opening
        else:
            response = self._response()
        gain, delay = moments(response)
        gain = (144. * gain + self.xy) / (144. + self.xx)
        if self.role == "wrong":
            gain, delay = np.roll(gain, 1), np.roll(delay, 1)
            response = np.roll(response, 1, axis=0)
        # Use the same calibrated travel for the displacement forecast.
        self.impulse = response * (gain / response.sum(1))[:, None]
        return gain, delay

    def act(self, q, request):
        request = np.asarray(request, float)
        if request.shape != (3,) or not np.isfinite(request).all():
            raise ValueError("Expected three finite requested increments")
        # CL1851 reserves the current column until this write has been chosen.
        self.model.step(q, np.zeros(3))
        gain, delay = self._estimate()
        ratio = np.clip(self.goal_gain / gain, .85, 1.20)
        shift = np.clip(delay - self.goal_delay, -1., .5)
        if self.role == "timing_only":
            ratio[:] = 1.
        if self.role == "gain_only":
            shift[:] = 0.
        self.reference += request
        step = rate(ratio * self.reference, np.clip(shift * request, -4., 4.),
                    self.position, self.previous, request, self.moving)
        self.model.x[:, 0] = step
        self.model.pred = np.einsum("jab,jb->ja", self.model.models, self.model.x)
        self.position += step
        self.previous = step.copy()
        self.moving = request != 0
        return step

    def forecast(self):
        """Displacement over two reads if the write is held, before feedback."""
        x = self.model.x
        return ((self.impulse * x).sum(1) + (self.impulse[:, 1:] * x[:, :-1]).sum(1))

    def end(self, q):
        self.model.step(q)
        quiet = ~self.model.x.any(axis=1)
        self.endpoints.append((np.where(quiet, self.position, 0.), np.array(q, float)))
