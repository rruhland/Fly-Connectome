"""CL1911. Shared rate readout after the first public low."""
import numpy as np

N = 15


def basis(n, horizon):
    if not np.isfinite(horizon) or n < 0:
        raise ValueError("Invalid opening phase")
    t = np.arange(n)[:,None]-horizon
    return np.exp(-.5*((t+3.-1.5*np.arange(N))/1.05)**2)/1.7


def apply(x, horizon, cut, w):
    if not 0 <= cut <= len(x) or w.ndim != 2 or w.shape[1] != 2*N or not np.isfinite(w).all():
        raise ValueError("Expected current low, clock and finite rate parameters")
    y = np.repeat(x[None], len(w), axis=0)
    f = basis(len(x), horizon)[cut:]
    y[:,cut:,2:] = 0.
    y[:,cut:,2::11] = (w[:,:N] @ f.T)[:,:,None]
    y[:,cut:,3::11] = (w[:,N:] @ f.T)[:,:,None]
    y[:,cut:,4::11] = 2.4
    y[:,cut:,5::11] = -2.56
    return y
