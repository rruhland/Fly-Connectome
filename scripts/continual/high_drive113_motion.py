"""CL2113. A bounded direct movement parameterized by joint endpoint, rate and time."""
import numpy as np

from . import rally_extension as old


def drive(code, reference, previous, limits):
    """Issue the earlier smooth exchange with a new joint endpoint."""
    step, lo, hi = np.array(limits)[:,:5]
    ref = np.array(reference)[:5]
    first = np.array(previous)[:5]*step
    path = old.curve(np.asarray(code),ref,first,46)
    u = np.empty((46,5))
    for k, q in enumerate(np.clip(path[1:],lo,hi)):
        u[k] = np.clip((q-ref)/step,-.8,.8)
        ref = np.clip(ref+step*u[k],lo,hi)
    return u
