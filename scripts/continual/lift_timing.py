"""CL1567. Dynamic travel for an observed arrival, without a motor rollout."""
import numpy as np


def delay(weights):
    """First moment of forward response, expressed in control intervals."""
    w = np.maximum(np.asarray(weights, float), 0.)
    if w.ndim != 2 or not w.shape[1] or not np.isfinite(w).all():
        raise ValueError('Invalid impulse response')
    mass = w.sum(axis=1)
    if (mass <= 0.).any():
        raise ValueError('Unobserved forward motion')
    return (w @ (np.arange(w.shape[1])+.5))/mass


def retain(step, rate, room, horizon, lag):
    """Smallest correction satisfying the desired reserve, subject to acceleration.

    The ordinary position and stopping bounds must be applied to the result.
    """
    if not np.isfinite(horizon) or not np.isfinite(lag).all() or (np.asarray(lag) < 0).any():
        raise ValueError('Invalid movement timing')
    reserve = np.floor(8*np.maximum(0., horizon-1-np.asarray(lag))+.5)
    return np.maximum(step, np.minimum(np.minimum(8, rate+4), reserve-room))
