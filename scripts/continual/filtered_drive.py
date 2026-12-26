"""CL1525. Public command-response calculations. No simulator or search."""
from pathlib import Path

import numpy as np

from . import drive_margin as old
from .queued_motion import references

ROOT = Path("artifacts/cl1525_filtered_drive")
OFFSETS = np.linspace(-1., 1., 5)
SCALES = np.array([.05, .5, .5, .003, .003, .003])
TARGETS = dict(speed=[.10, 0.], angle=[0., 1.])


def response(q, history, limits, filters, rate):
    """Predict measured joints from bounded references. Read k precedes write k."""
    length = filters.shape[1]
    assert history.shape == (length, 5)
    ref = references(history[-1], rate, limits)
    changes = np.diff(np.vstack((history[:-1], ref)), axis=0)
    x = np.lib.stride_tricks.sliding_window_view(changes, length, axis=0)
    velocity = np.einsum("tij,ij->ti", x[:, :, ::-1], filters)
    return q+np.vstack((np.zeros(5), np.cumsum(velocity, axis=0)))


def interpolate(q, times):
    i = np.floor(times).astype(int)
    if min(i) < 0 or max(i)+1 >= len(q):
        raise ValueError("Outside the measured or predicted tape")
    return q[i]+(times-i)[:, None]*(q[i+1]-q[i])


def window(arm, shift, forecast, at, q):
    """Speed, loft, yaw, center and fixed-response forward estimate."""
    times = at+OFFSETS
    points = interpolate(q, np.r_[times-1, times])
    poses = arm.pose(points)
    poses[:, :3] += shift
    poses[:, 3:] *= np.sign(poses[:, 4:5])
    prev, now = np.split(poses, 2)
    center, n = now[:, :3], now[:, 3:]
    dt = times[:, None]/60-forecast[2]
    v = forecast[3:6]
    acc = np.array([0., 0., -9.81])-.13*np.linalg.norm(v)*v
    ball = np.array([forecast[0], -1.53, forecast[1]])+dt*(v+.5*dt*acc)
    incoming = v+dt*acc
    dpose = (now-prev)*60.
    speed = (n*dpose[:, :3]-(ball-center)*dpose[:, 3:]).sum(axis=1)
    loft = np.rad2deg(np.arcsin(n[:, 2]))
    yaw = np.rad2deg(np.arctan2(n[:, 0], n[:, 1]))
    forward = .9*incoming[:, 1]+n[:, 1]*(1.7*speed-1.6*(n*incoming).sum(axis=1))
    return np.column_stack((speed, loft, yaw, center, forward))


def basis(filters, at, count):
    """The five CL1516 pulses and five temporary smooth position changes."""
    first = old.pulse(filters, at, count)
    k = np.arange(count)
    keep = k[(k >= max(8, at-11)) & (k < at+5)]
    phase = ((np.arange(count+1)-keep[0])/len(keep)).clip(0., 1.)
    bump = .5-.5*np.cos(2*np.pi*phase)
    second = np.repeat(np.diff(bump)[:, None], 5, axis=1)
    eye = np.eye(5)
    blocks = []
    for x in (first, second):
        scale = np.max(abs(x), axis=0)
        assert min(scale) > 1e-9
        blocks.append((old.MAX_CHANGE*x/scale)[:, :, None]*eye)
    return np.concatenate(blocks, axis=2)


def balanced(rate, edit):
    """One shared scale covers both signs before the exact reference limits."""
    room = np.minimum(old.MAX_CHANGE, np.maximum(0., .8-abs(rate)))
    active = abs(edit) > 1e-12
    scale = min(1., float(np.min(room[active]/abs(edit[active]), initial=1.)))
    return scale, edit*scale


def linear(predict, rate, fields, epsilon=1e-4):
    def diff(x):
        return (predict(np.clip(rate+epsilon*x, -.8, .8))-
                predict(np.clip(rate-epsilon*x, -.8, .8)))/(2.*epsilon)
    effects = np.stack([diff(x) for x in fields.transpose(2, 0, 1)], axis=2)
    return effects[:, :6]/SCALES[None, :, None]


def protect(jac):
    """Find directions that leave the blade center fixed at the cue's deadline."""
    _, s, vt = np.linalg.svd(jac[2, 3:6])
    null = vt[sum(s > 1e-6):].T
    singular = np.linalg.svd(jac[2, :2]@null, compute_uv=False)
    return null, dict(position=s.tolist(), singular=singular.tolist(),
                      rank=int(sum(singular > 1e-6)))


def passes(effect, name, sign):
    speed, loft, yaw = effect[:, :3].T
    if name == "speed":
        ok = (sign*speed >= .05) & (abs(loft) <= .5)
    elif name == "angle":
        ok = (sign*loft >= .5) & (abs(speed) <= .05)
    else:
        raise ValueError(name)
    return bool(np.all(ok & (abs(yaw) <= .5) & (np.linalg.norm(effect[:, 3:6], axis=1) <= .003)))


def projected(predict, rate, fields, jac, null, check=None):
    """Two closed-form diagnostic targets. Match the full time window."""
    matrix = (jac@null).reshape(-1, null.shape[1])
    baseline = predict(rate)
    out = {}
    for name, request in TARGETS.items():
        y = np.tile(np.r_[request, np.zeros(4)]/SCALES, len(OFFSETS))
        x = np.linalg.solve(matrix.T@matrix+.1*np.eye(matrix.shape[1]), matrix.T@y)
        scale, edit = balanced(rate, fields@(null@x))
        arms = {}
        for sign in (-1, 1):
            rates = np.clip(rate+sign*edit, -.8, .8)
            effect = predict(rates)-baseline
            if check is not None:
                check(name, sign, rates)
            arms[str(sign)] = dict(passes=passes(effect, name, sign), effect=effect.tolist())
        out[name] = dict(scale=scale, peak=float(abs(edit).max()), arms=arms,
                         passes=all(a["passes"] for a in arms.values()))
    return out
