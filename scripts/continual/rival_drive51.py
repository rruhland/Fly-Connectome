"""CL2051. Smooth rates with independent approach and contact leverage."""
import numpy as np


def envelope(t):
    """Read-indexed basis functions driven by the estimated encounter time."""
    k = np.arange(46) + .5
    end = np.clip(t-4.,8.,32.)
    charge = np.where(k<end, np.sin(np.pi*k/end)**2, 0.)
    late = np.maximum(0.,1.-abs((k-(end+1.))/6.))
    push = np.sin(.5*np.pi*late)**2
    return np.stack([charge*(10./end), push],axis=1)


def drive(tape, z, f, change):
    # A common correction mirrors pan and roll at the center line.
    sign = 1. if f[0]>=0. else -1.
    axis = np.array([sign,1.,1.,1.,sign])
    delta = np.asarray(change).reshape(2,5)
    if not np.isfinite(delta).all():
        raise ValueError("invalid motor correction")
    return np.clip(tape+envelope(z[10]) @ delta * axis, -.8,.8)


def proposed():
    # Opposite pairs make the observed response to a given change comparable.
    rng = np.random.default_rng(205100)
    scale = np.array([.28,.19,.21,.26,.38,.24,.20,.26,.34,.37])
    directions = np.vstack((np.eye(10),rng.normal(0.,.62,size=(31,10)).clip(-1.5,1.5)))
    v = scale * directions
    return np.vstack([np.zeros(10),v,-v])
