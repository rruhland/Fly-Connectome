"""CL1911. Share a learned late rate response across joints and releases."""
import numpy as np

CENTERS = np.arange(2., 18., 1.75)
N = len(CENTERS)


def available(frames, count):
    if count not in (1, 2):
        raise ValueError("Expected first or second observed low")
    return next((j for j, f in enumerate(frames) if f["effect"]["n"] >= count), len(frames))


def apply(x, horizon, cut, w):
    """Public elapsed phase and online observer coefficients only."""
    if not 0 <= cut <= len(x) or not np.isfinite(horizon) or w.ndim != 2 or w.shape[1] != 2*N:
        raise ValueError("Invalid availability, phase or weights")
    y = np.repeat(x[None], len(w), axis=0)
    basis = np.exp(-.5*((np.arange(cut, len(x))[:,None]-horizon-CENTERS)/1.18)**2)/1.6
    y[:,cut:,2::11] += (w[:,:N] @ basis.T)[:,:,None]
    y[:,cut:,3::11] += (w[:,N:] @ basis.T)[:,:,None]
    return y
