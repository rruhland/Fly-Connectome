"""CL1855. Velocity by available displacement per estimated remaining read."""
import numpy as np


def describe(frames, origin, state):
    """Inputs through the opening read only. The age and revised optics stay live in x."""
    if not frames:
        return None
    opening = frames[0]["opening"]
    speed = opening["rise"]/opening["ratio"]
    lead = frames[0]["choice"]["originalH"]-33*speed/9.81
    weights = np.asarray(state)[:24].reshape(3, 8)
    # Group delay of each joint's completed fraction at low frequency.
    lag = (weights@np.arange(1., 9.)/weights.sum(1).clip(.3, 2.)).clip(1., 5.)
    return lead, speed, lag, 34+np.minimum(np.array(origin), 0.)


def rates(x, context, w, erase=False):
    out = np.broadcast_to(x, (len(w), *x.shape)).copy()
    if context is None:
        return out
    lead, speed, lag, room = context
    # Flight at a weak rebound ratio and flight at the desired height, in reads.
    eta = lead + 60*.62*speed/9.81 - np.arange(len(x))[None, :, None]
    left = np.maximum(2.5, eta + 60*np.sqrt(.10/9.81)-lag)
    b, time, gain, bias, body, vel, lag_gain, speed_gain, first, *trim = w.T[:, :, None, None]
    blend = b.clip(0., 1.) * np.clip((time-eta)/2.4+.5, 0., 1.)
    k = (np.zeros_like(left) if erase else 1/left)*gain
    c = out[:, :, 2:].reshape(len(w), len(x), 3, 11)
    c *= (1-blend[..., None])
    slope = np.clip((eta-lag)/3., -1., 1.)
    c[..., 0] += blend*(bias + lag_gain*(lag-2.6) + speed_gain*(speed-2.05)/.3
                        + first*slope + np.concatenate(trim, axis=-1)-k*room)
    c[..., 1] += blend*body
    # Subtract the inherited spring and damping once for the new component.
    c[..., 2] += blend*(2.4-24*k)
    c[..., 3] += blend*(vel-2.56)
    return out
