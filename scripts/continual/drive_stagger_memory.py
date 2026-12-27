"""CL1900. One public camera key retrieves a demonstrated change in joint rates."""
import numpy as np

from .drive_stagger import PREFIX
from .return_effect import pulse

SCALE = np.array([.04, .04, .06, .3, .45, .55])


def retrieve(key, adjustment, f, tape, limits):
    dist = float(np.linalg.norm(np.subtract(f, key)/SCALE))
    if dist > 1.5:
        return dist, None
    clock = np.clip(60*f[2]+2., PREFIX+5., 44.)
    profile = np.diff(pulse(len(tape), PREFIX, clock), axis=0)
    change = np.reshape(adjustment, (2, 5))
    variants = [np.zeros_like(change), change, change*[[1.], [0.]], -change]
    batch = np.clip(tape+(profile@variants)/limits[0], -.8, .8)
    assert (batch[:, :PREFIX] == tape[:PREFIX]).all()
    return dist, batch
