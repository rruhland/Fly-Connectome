"""CL1907. Direct RBF rate readout on a public phase clock and online body estimate."""
import numpy as np

CENTERS = np.arange(-7.5, 11., 2.)
WIDTH = 1.15
SIZE = 2*len(CENTERS)+1


def features(n, horizon):
    if n < 0 or not np.isfinite(horizon):
        raise ValueError("A finite initial optical forecast is required")
    phase = np.arange(n)-horizon
    return np.exp(-.5*((phase[:,None]-CENTERS)/WIDTH)**2)/1.45


def rates(x, horizon, weights):
    """Batched affine coefficients. Reuse drive_loop's public, ongoing observer."""
    x = np.asarray(x, float)
    weights = np.asarray(weights, float)
    if x.ndim != 2 or x.shape[1] != 35 or weights.ndim != 2 or weights.shape[1] != SIZE:
        raise ValueError("Unexpected rate or parameter dimension")
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite rate parameter")
    y = np.zeros((len(weights), *x.shape))
    y[:,:,:2] = x[None,:,:2]
    a = y[:,:,2:].reshape(len(y),len(x),3,11)
    f = features(len(x),horizon)
    a[:,:,:,0] = (weights[:,:10]@f.T)[:,:,None]
    a[:,:,:,1] = (weights[:,10:20]@f.T)[:,:,None]
    # Cancel the old positional spring and rate momentum inside drive_loop.
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = -2.56
    a[:,:,:,5] = weights[:,None,None,-1]*f.sum(1)[None,:,None]
    return y
