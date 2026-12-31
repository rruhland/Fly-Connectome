"""CL2064. Direct posterior-weighted joint feedback, entirely from public history."""
import numpy as np
from . import response_rate39 as base, flex_read61 as optical

WIDTH = 6
DIM = WIDTH*3


def combine(theta, weights):
    p = np.asarray(theta)
    a = np.asarray(weights)
    if (p.shape != (4, DIM) or a.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(a).all() or (a < 0.).any() or not np.isclose(a.sum(), 1.)):
        raise ValueError("expected one coefficient bank and probability vector")
    return a @ p


def modify(theta, prior, weights, ref, rate, q, dq, gap, speed):
    """Use joint bias corrections before steering and both rate limiters."""
    out = base.modify(prior, np.zeros(len(q)), weights, ref, rate, q, dq, gap, speed)
    p = np.asarray(theta).reshape(-1, 3, WIDTH)
    screen = np.column_stack((np.ones(len(q)), (gap-.065)/.10, speed/1.4))
    pitch = np.stack((q/22., dq/5., (ref-q)/12.), axis=2)
    delta = ((p[:, :, :3] * screen[:, None, :].clip(-1.5, 1.5)).sum(axis=2)
             + (p[:, :, 3:] * pitch.clip(-2., 2.)).sum(axis=2))
    out[:, ::base.field_rates.WIDTH] += delta
    return out


def optical_cost(log):
    """Use the ordinary active public trajectory and no post-expiry samples."""
    end = max((k+1 for k, (_, req, _) in enumerate(log) if req.enabled), default=0)
    if not end:
        return None
    rows = [obs for obs, _, _ in log[:end]]
    start = rows[0]
    if start.blade is None:
        return None
    q = np.array([obs.q for obs in rows])[:, 1:4]
    relative = np.rint((q-q[0]) * (4096./(2*np.pi)))
    stamps = []
    for k, obs in enumerate(rows):
        if abs(obs.time-start.time-k/30.) > 1.e-8:
            raise ValueError("expected 30 Hz public observations")
        for f in obs.frames:
            if f.processed > obs.time+1.e-8:
                raise ValueError("future observation")
            if f.face is not None:
                stamps.append([f.stamp-start.time, f.face[1]])
    return optical.errors(relative, stamps, start.blade[2])
