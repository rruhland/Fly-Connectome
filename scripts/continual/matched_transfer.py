"""Construct an equal-weight prior with the selector's joint design energy."""

import numpy as np


def matched_prior(history, weights):
    """Preserve each joint's weighted design trace, excluding target energy."""
    design_energy = np.trace(history[..., :-1, :-1], axis1=-2, axis2=-1)
    total_energy = design_energy.sum(axis=0)
    chosen_energy = weights @ design_energy
    equal_weight = np.divide(
        chosen_energy, total_energy, out=np.zeros_like(total_energy), where=total_energy > 0
    )
    return history.sum(axis=0) * equal_weight[:, None, None]
