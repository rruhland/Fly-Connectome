"""CL1895. Camera-conditioned blending of the current direct joint-rate proposal."""
import numpy as np

ROLES = ("base", "camera", "early", "late", "clock", "fixed", "maximum")
KNOTS = (-4., -3., -1., 0., 1., 2., 3.)
WEIGHTS = (0., -.35, -.75, -.75, .75, .75, 0.)


def signed_weight(index, revision, ratio, horizon, role="camera"):
    """Only the current public forecast and time since activation enter the blend."""
    if role not in ROLES[:-1] or index < 0:
        raise ValueError("Invalid mode or receipt index")
    if index < 5 or role == "base":
        return 0.
    if role != "fixed" and (revision != 1 or not .53 <= ratio <= .72):
        return 0.
    h = 9-index if role in ("fixed", "clock") else horizon
    if h is None or not np.isfinite(h):
        return 0.
    h += int(role == "late")-int(role == "early")
    return float(np.interp(h, KNOTS, WEIGHTS, left=0., right=0.))


def blend(x, weights):
    """Interpolate in rate space before clipping, preserving limit and visual age."""
    x, w = np.asarray(x, float), np.asarray(weights, float)
    if (x.ndim != 2 or x.shape[1] != 35 or w.ndim != 2 or w.shape[1] != len(x)
            or not np.isfinite(w).all() or np.any(abs(w) > 1)):
        raise ValueError("Expected one signed fraction per active decision")
    out = np.repeat(x[None], len(w), axis=0)
    a = out[:, :, 2:].reshape(len(w), len(x), 3, 11)
    magnitude = np.abs(w)[:, :, None]
    a *= 1.-magnitude[:, :, :, None]
    a[:, :, :, 0] += 8*w[:, :, None]
    # The existing motor adds +.32 v and -.10 u after the affine readout.
    a[:, :, :, 2] += 2.4*magnitude
    a[:, :, :, 3] -= 2.56*magnitude
    return out
