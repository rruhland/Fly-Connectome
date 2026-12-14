"""Causal joint increment estimates from encoders and commanded setpoints."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Response:
    """Independent regularized two-input regressions, one for each joint."""

    weights: np.ndarray = field(default_factory=lambda: np.tile([0., .5], (5, 1)))
    inverse: np.ndarray = field(default_factory=lambda: np.tile(np.eye(2) / .05**2, (5, 1, 1)))
    count: int = 0

    def predict(self, previous, current, target):
        """Predict one increment and return feature leverage (not a probability)."""
        x = np.stack((current - previous, target - current), axis=1)
        p = np.einsum('ijk,ik->ij', self.inverse, x)
        return (self.weights * x).sum(1), (p * x).sum(1)

    def observe(self, previous, current, target, following):
        x = np.stack((current - previous, target - current), axis=1)
        p = np.einsum('ijk,ik->ij', self.inverse, x)
        gain = p / (1. + (p * x).sum(1))[:, None]
        residual = (following - current) - (self.weights * x).sum(1)
        self.weights += gain * residual[:, None]
        self.inverse -= gain[:, :, None] * p[:, None, :]
        self.count += 1

    def contrasts(self, targets):
        """Offline diagnostic only. All options begin at the same velocity and pose."""
        position = np.zeros_like(targets[1:, 0])
        velocity = np.zeros_like(position)
        for change in (targets[1:] - targets[0]).transpose(1, 0, 2):
            velocity = self.weights[:, 0] * velocity + self.weights[:, 1] * (change - position)
            position += velocity
        return position
