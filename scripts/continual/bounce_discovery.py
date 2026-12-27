"""CL1812. Estimate joint response at the observed frequency, then issue one rate."""
import math

import numpy as np

N = 15
STEP = 360 / 4096


def clock(frames, renew=True):
    """One decision to switch. A missing request cannot start the new motor."""
    switch = last = request = None
    revised = False
    rows = []
    for j, frame in enumerate(frames):
        e, c = frame["effect"], frame["choice"]
        if e["n"] >= 1 and e["request"]:
            request = e["request"]
            revised |= e["n"] == 1 and e["ratio"] is not None
        if not revised or c["ratio"] <= .71 or c["originalH"] > -.5:
            continue
        interval = -60 * request["incoming"] / 9.81
        now = frame["obs"]["now"] + .5
        if switch is None:
            if interval < 8:
                return None, np.empty((0, 3))
            switch = j
            period = min(12., interval)
            phase = 30 * (now - request["time"]) / period
            entry = now
        else:
            phase += 30 * (now - last) / period
            if renew:
                interval = min(12., max(6., interval))
                correction = 30 * (now - request["time"]) / interval - phase
                phase += .25 * ((correction + .5) % 1. - .5)
                period += .25 * (interval - period)
        last = now
        rows.append([phase, period, math.exp(-6 * (now - entry))])
    if switch is not None and len(rows) + switch != len(frames):
        raise ValueError("Revised forecast regressed")
    return switch, np.asarray(rows).reshape(-1, 3)


def response(memory, issued, encoder):
    """Update on differences through this read. Exclude this read's write."""
    history = np.zeros((3, 8))
    w = memory[:24].reshape(3, 8).copy()
    cov = memory[24:].reshape(24, 24).copy()
    if len(issued) != len(encoder):
        raise ValueError("Need pre-activation reference and past commands only")
    for du, dq in zip(np.diff(issued, axis=0), np.diff(encoder, axis=0), strict=True):
        history[:, 1:] = history[:, :-1]
        history[:, 0] = du * STEP
        for j, x in enumerate(history):
            s = slice(8*j, 8*j+8)
            gain = cov[:, s] @ x
            k = gain / (1 + x @ gain[s])
            w += k.reshape(3, 8) * (dq[j] - x @ w[j])
            cov -= np.outer(k, gain)
    return w


def design(rows, taps):
    """Project a sinusoid forward through the encoder lag to learn phase advance."""
    phase, period, transition = rows.T
    a = np.exp(2j * np.pi * phase)
    response = np.exp(2j * np.pi * np.arange(1, 9) / period[:, None]) @ taps.T
    m = a[:, None] * response
    slow = (period - 9.) / 3.
    # One common weight per feature, evaluated at each joint's lag.
    return np.stack(np.broadcast_arrays(
        np.ones_like(m.real), a.real[:, None], a.imag[:, None],
        m.real, m.imag, slow[:, None] * m.real, slow[:, None] * m.imag,
        transition[:, None], transition[:, None] * a.real[:, None]), axis=2)


def controls(x, start, basis, weights):
    """Feed the CL1608 public local feedback coefficients and preserve caps."""
    w = np.asarray(weights)
    if w.ndim != 2 or w.shape[1] != N:
        raise ValueError("Expected batch of joint laws")
    out = np.repeat(x[None], len(w), axis=0)
    if start is not None:
        new = out[:, start:, 2:].reshape(len(w), -1, 3, 11)
        new[:] = 0.
        new[..., 0] = np.einsum("taj,bj->bta", basis, w[:, :9])
        new[..., 1:7] = w[:, None, None, 9:]
    return out
