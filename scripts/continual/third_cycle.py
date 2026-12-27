"""CL1911. Continuous three-cycle rate envelopes for a mechanical diagnostic."""
import numpy as np


# Offset of first lifting request from the public forecast, two spacings,
# per-axis timing offsets, then six three-axis rate extrema.
MEAN = np.r_[-1.8, 6.6, 6.2, 0., 0., 0., np.repeat([9., -7., 2., -9., 2., -10.], 3)]
SCALE = np.r_[1., 1., 1., .5, .5, .5, np.repeat([3., 3., 5., 4., 5., 4.], 3)]


def extrema(forecast, w):
    a = forecast+w[:,0,None]+w[:,3:6]
    b = a+w[:,1,None]
    c = b+w[:,2,None]
    return np.stack((a-3.75, a, (a+b)/2, b, (b+c)/2, c, c+3.), axis=1)


def rates(n, forecast, w, suppress=False):
    """No ball outcomes or body parameters enter this calculation."""
    w = np.asarray(w, float)
    if n < 0 or not np.isfinite(forecast) or w.ndim != 2 or w.shape[1] != len(MEAN):
        raise ValueError("Expected read count, initial forecast and one envelope per row")
    if not np.isfinite(w).all() or np.any(w[:,1:3] <= 0):
        raise ValueError("Extrema must have positive separation and finite rates")
    times = extrema(forecast, w)
    values = np.pad(w[:,6:].reshape(len(w), 6, 3), ((0, 0), (0, 1), (0, 0)))
    t = np.arange(n)[None,:,None]
    out = np.repeat(values[:,:1], n, axis=1)
    for j in range(6):
        a, b = times[:,j:j+1], times[:,j+1:j+2]
        step = .5-.5*np.cos(np.pi*((t-a)/(b-a)).clip(0., 1.))
        out += step*(values[:,j+1:j+2]-values[:,j:j+1])
    if suppress:
        out = np.where(t > times[:,1:2], np.minimum(out, 0.), out)
    return out


def requests(x, forecast, w, start=0, suppress=False):
    """Transmit the requested rates through the existing CL1608 limiter."""
    if not 0 <= start <= len(x):
        raise ValueError("Invalid availability")
    y = np.repeat(x[None], len(w), axis=0)
    a = y[:,start:,2:].reshape(len(w), len(x)-start, 3, 11)
    a[:] = 0.
    a[:,:,:,0] = rates(len(x), forecast, w, suppress)[:,start:]
    # Cancel the inherited spring and momentum, keeping visual age and braking.
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = -2.56
    return y
