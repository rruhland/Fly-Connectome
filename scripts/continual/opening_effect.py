"""CL1723. Direct activation readout learned from signed movement effects."""
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1723_opening_effect")
MENU = [(0, 0, 0, (0, 0, 0))] + [
    (lag, length, effort, vector) for lag, length, effort, vector in product(
        (0, 2), (2, 4), (3, 8, 22), product((-1, 0, 1), repeat=3)) if any(vector)]
ROLES = ("prior", "full", "erased", "reverse", "fixed", "no_ready", "no_slope", "no_pitch")
SCALES = {"vy": .20, "y": .076}


def activation(prefix, ready):
    """Only call with the trace through and including the first rate decision."""
    current = prefix[-1]
    if not current["choice"] or any(t["choice"] for t in prefix[:-1]):
        raise ValueError("Expected activation at the final sample")
    points = []
    for f in prefix:
        for p in f["obs"]["samples"]:
            if p and p["vz"] is not None and p["vz"] < -.1:
                if not points or p["t"] > points[-1]["t"]:
                    points.append(p)
    slope = 0.
    if len(points) >= 2:
        a, b = points[0], points[-1]
        slope = (b["y"] - a["y"]) / (b["t"] - a["t"])
    y = points[-1]["y"] if points else 0.
    q = float(np.mean(current["encoder"]))
    x = [1., slope / .050, y / .012, q / .65, ready / .70,
         current["choice"]["originalH"] - 8., (current["rateReadout"]["speed"] - 2.) / .15]
    return np.clip(x, -2., 2.)


def rates(x, indices):
    """Add one bounded bias to the existing closed-loop requested rates."""
    out = np.repeat(x[None], len(indices), axis=0)
    for j, action in enumerate(indices):
        lag, length, effort, direction = MENU[action]
        out[j, lag:lag + length, 2::11] += effort * np.array(direction)
    return out


def regress(x, y, keep, penalty):
    # Each candidate has its own target mask. Missing is not a stationary ball.
    y = np.asarray(y)
    out = []
    for v, mask in zip(y.T, keep.T, strict=True):
        a = x[mask]
        reg = np.diag([1.] + [penalty] * (x.shape[1] - 1))
        out.append(np.linalg.solve(a.T @ a + reg, a.T @ v[mask]))
    return np.array(out)


def reward(rows):
    n, high, floor, turns, commands, tail = (
        np.array([r[k][:len(MENU)] for r in rows])
        for k in ("hits", "high", "floor", "turns", "issued", "tail"))
    def change(v):
        return v - v[:, :1]
    gain = change(.40 * n + .24 * high + .36 * floor + .55 * (n > 0) + .25 * (high > 0))
    extra = (np.maximum(0, change(turns)) + np.maximum(0, change(commands)))
    return gain + .55 * np.minimum(0, gain) - .22 * extra - .12 * np.maximum(0, change(tail))


def learn(x, data, utility):
    """Fit outcomes and compile score differences into three quadratic readouts."""
    gain = regress(x, utility, np.ones_like(utility, dtype=bool), 36.)
    policy = np.zeros((3, len(gain), x.shape[1], x.shape[1]))
    policy[:, :, 0] = gain
    fitted = {}
    for key, scale in SCALES.items():
        y = data[key]
        mask = np.isfinite(y)
        base = regress(x, y[:, :1], mask[:, :1], 16.)[0]
        delta = regress(x, y - y[:, :1], mask & mask[:, :1], 16.)
        fitted[key] = dict(base=base.tolist(), delta=delta.tolist())
        # Steering accounts for one power when both errors drop from scale to zero.
        for j, sign in ((0, 1), (2, -1)):
            policy[j] -= .5 / scale ** 2 * np.einsum("ai,aj->aij", delta, delta + sign * 2 * base)
    scores = np.einsum("ni,aij,nj->na", x, policy[0], x)
    assert np.isfinite(policy).all() and not np.any(scores[:, 0])
    return dict(policy=policy.tolist(), fixed=int(np.argmax(scores.mean(axis=0))), fitted=fitted)


def decide(x, model, policy):
    """Choose a rate change once. No simulator, future observations or rollouts."""
    if x is None:
        return [0] * len(ROLES)
    def select(w, omit=None):
        z = x.copy()
        if omit is not None:
            z[omit] = 0.
        return int(np.argmax(z @ w @ z))
    full, erased, reverse = policy
    return [0, select(full), select(erased), select(reverse), model["fixed"],
            select(full, 4), select(full, 1), select(full, 3)]
