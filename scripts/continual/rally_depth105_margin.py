"""CL2105. Extend the prior closure with velocity-dependent pan and roll."""
import numpy as np
from . import rally_depth105_close as close


def pulse(f, x, mode, k, step):
    u = close.pulse(f, x, mode[:15], k, step)
    t = np.arange(len(u))
    shape = np.maximum(0.,1.-np.abs(t-5.)/4.)
    u[:,[0,4]] += np.outer(shape*f[3],mode[15:])
    return u
