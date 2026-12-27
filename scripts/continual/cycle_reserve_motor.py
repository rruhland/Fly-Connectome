"""CL1818. Public phase governor and gradual shaft feedback. No evaluator imports."""
import math

import numpy as np

from . import bounce_discovery as rate


def track(frames, switch, mode="active"):
    """Read only observations and the latest public forecast through the current tick."""
    if mode not in ("active", "zero", "constant", "reverse"):
        raise ValueError("Unknown intervention")
    if switch is None:
        return np.empty((0, 3)), np.empty(0)
    request = None
    phase = None
    rows, steering = [], []
    signal = 0.
    for j, frame in enumerate(frames):
        e = frame["effect"]
        if e["n"] >= 1 and e["request"]:
            request = e["request"]
        if j < switch:
            continue
        obs = frame["obs"]
        now = obs["now"] + .5
        lead = request["time"] - now
        period = min(12., max(6., -60*request["incoming"]/9.81))
        if phase is None:
            entry = now
            interval = period
            phase = -30*lead/period
        else:
            delta = 30*(now-last)
            if not math.isclose(delta, 1., abs_tol=1.e-8):
                raise ValueError("Expected 30 Hz exchange")
            step = delta/interval
            err = -30*lead/period - (phase + step)
            phase += min(1/8, max(1/12, step + .25*(err - math.floor(err+.5))))
            interval += .25*(period-interval)
        last = now
        shaft = obs.get("shaft")
        value = 0.
        if shaft:
            offset = shaft["y"] + shaft["vy"]*(max(0., lead)+interval/30)
            value = min(1., max(-1., -offset/.060))
        if mode == "constant":
            value = .5
        elif mode == "zero":
            value = 0.
        elif mode == "reverse":
            value *= -1
        signal += (value-signal)/3
        rows.append([phase, interval, math.exp(-6*(now-entry))])
        steering.append(signal)
    return np.array(rows), np.array(steering)


def controls(x, switch, basis, steering, weights):
    """Add one signed rate shared by all three pitch joints before limits."""
    w = np.asarray(weights)
    out = rate.controls(x, switch, basis, w[:, :15])
    if switch is not None:
        out[:, switch:, 2::11] += w[:, None, 15, None] * steering[None, :, None]
    return out
