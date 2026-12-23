"""Estimate physical response to a command tape, offline only.

Fit one causal step response per lift joint to pre-Reactive-7 exchanges.
Apply the same model to both tapes at the recorded acknowledgement times.
The alternate tape does not change the camera observations, the ball flight,
the sampling schedule or the initial pose. It cannot demonstrate a bounce.
"""
import json
from pathlib import Path

import numpy as np


# The first read (~25 ms after acknowledgement) shows essentially no
# movement. Fit the following nine reads, then retain the settled gain.
_AGE_MS = 25. + np.arange(10) * (1000. / 30.)


def _design(times, ack, steps):
    """Piecewise linear step responses, zero before the first delayed read."""
    age = times[:, None] - ack
    weights = np.stack([np.interp(age, _AGE_MS, column)
                        for column in np.eye(len(_AGE_MS))[1:]], axis=-1)
    return np.einsum("ijk,jl->lik", weights, steps[:, 1:4])


def _tape(d):
    start = d["active"]
    rows = [r for r in d["exchanges"] if r["sampled"] >= start]
    times = np.array([1000 * (r["sampled"] - start) for r in rows])
    ack = np.array([1000 * (r["ack"] - start) for r in rows])
    q = np.array([r["q"][:5] for r in rows])
    steps = np.degrees([np.subtract(r["issued"][:5], r["ref"][:5]) for r in rows])
    if (not len(rows) or times[0] != 0 or np.any(np.diff(times) <= 0)
            or np.any(ack < times) or not all(np.isfinite(x).all() for x in (times, ack, q, steps))):
        raise ValueError("Invalid active exchanges")
    return times, ack, q, steps


def fit(root=Path("runs/ready")):
    """Ridge fit on the older 100 deg/s, 400-output arm logs only."""
    features, targets = [], []
    for path in sorted((Path(root) / "drops").glob("*.json")):
        d = json.loads(path.read_bytes())
        if (d.get("speed_deg_s") != 100 or "lateral7" in d or "stroke8" in d or d.get("active") is None
                or d["summary"]["demo"] or d.get("acceleration_raw") != 100
                or d["drive"]["requested_caps_raw"][1:4] != [400] * 3):
            continue
        times, ack, q, steps = _tape(d)
        features.append(_design(times, ack, steps))
        targets.append(np.degrees(q[:, 1:4] - q[0, 1:4]))
    if not features:
        raise ValueError("No matching pre-Reactive-7 exchanges")
    x = np.concatenate(features, axis=1)
    y = np.concatenate(targets).T
    # Penalize large gains and changes between adjacent response knots.
    eye = np.eye(x.shape[-1])
    delta = np.diff(eye, axis=0)
    penalty = eye + 10 * delta.T @ delta
    xt = x.transpose(0, 2, 1)
    return np.linalg.solve(xt @ x + penalty, xt @ y[:, :, None])[:, :, 0]


def feedback(model, d, *, delay_ms=0.):
    """Causal map from previously issued steps to each later pitch reading.

    Only the recorded schedule and initial encoders are used. Quantize to
    servo counts before feeding the next observation back to the learner.
    """
    times, ack, q, _ = _tape(d)
    age = times[:, None] - ack - delay_ms
    curves = np.column_stack((np.zeros(3), model))
    gain = np.stack([np.interp(age, _AGE_MS, curve) for curve in curves],axis=-1)

    def sample(steps):
        i = len(steps)
        if not i:
            return q[0,1:4].copy()
        delta = (gain[i,:i] * np.asarray(steps)[:,1:4]).sum(axis=0)
        return q[0,1:4] + np.rint(delta*4095/360)*(2*np.pi/4095)
    return sample


def _speed(times, z, window):
    """Central 66 ms difference, including timing sensitivity at all knots."""
    if window is None:
        return None, None
    lo, hi = window
    if not 0 <= lo <= hi or hi + 33 > times[-1]:
        return None, None
    # The initial pose is held before release. No extrapolation at log end.
    def rate(t):
        return (np.interp(t + 33, times, z) - np.interp(t - 33, times, z)) / .066
    knots = np.r_[times - 33, times + 33, lo, hi]
    speeds = rate(knots[(knots >= lo) & (knots <= hi)])
    return round(float(rate((lo + hi) / 2))), [round(float(speeds.min())), round(float(speeds.max()))]


def estimate(model, times, ack, q0, steps):
    """Estimated angular trajectory at the actual read times, in radians."""
    angles = np.tile(q0, (len(times), 1))
    shift = np.einsum("lik,lk->il", _design(times, ack, steps), model)
    angles[:, 1:4] += np.radians(shift)
    return angles


def compare(model, d, steps, arm, return_ms=None, *, delay_ms=0.):
    """Use active N x 5 rounded degree increments and optional return window.

    The first window comes from the archived starting-plane estimate. The
    return window, if supplied, must come independently from the recording.
    Ranges vary the assumed time only. They are not prediction intervals.
    """
    times, ack, q, recorded = _tape(d)
    steps = np.asarray(steps, dtype=float)
    if steps.shape != recorded.shape or not np.isfinite(steps).all() or len(times) < 3:
        raise ValueError("Need matching finite active steps and at least three reads")
    first = None
    cue = d["summary"]["motion"].get("crossing")
    if cue:
        center, half = cue["crossing_ms"], cue["variation_ms"]
        first = (max(0, center - half), center + half)

    def metrics(angles):
        z = 1000 * arm.pose(angles)[:, 2]
        z -= z[0]
        onset, onset_range = _speed(times, z, first)
        back, back_range = _speed(times, z, return_ms)
        dt = np.diff(times)[:, None] / 1000
        omega = np.degrees(np.diff(angles[:, 1:4], axis=0)) / dt
        accel = 2 * np.diff(omega, axis=0) / (dt[1:] + dt[:-1])
        return dict(first_mm_s=onset, first_range_mm_s=onset_range,
                    return_mm_s=back, return_range_mm_s=back_range,
                    peak_mm=round(float(z.max()), 1),
                    rms_deg_s2=round(float(np.sqrt(np.mean(accel ** 2))), 1))

    return dict(measured=metrics(q),
                fitted=metrics(estimate(model,times,ack+delay_ms,q[0],recorded)),
                proposed=metrics(estimate(model,times,ack+delay_ms,q[0],steps)))
