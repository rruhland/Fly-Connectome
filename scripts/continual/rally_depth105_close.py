"""CL2105. Preserve closing rate throughout the last supported camera adjustment."""
import numpy as np

from . import rally_depth105 as motion


def pulse(f, x, mode, k, step):
    # Two smooth phases centred separately before optical arrival and
    # during the remaining rear travel. No future inputs.
    arrival = 60.*(f[2] + .012*x[10]) - k
    t = np.arange(22) - arrival
    lead = np.maximum(0.,1.-np.abs((t-1.5)/4.5))
    through = np.maximum(0.,1.-np.abs((t-5.3)/3.3))
    blend = np.maximum(0.,1.-np.abs((t+4.)/4.))
    u = np.outer(lead,mode[:5])+np.outer(through,mode[5:10])+np.outer(blend,mode[10:])
    return u * [np.sign(f[0]),1.,1.,1.,np.sign(f[0])]
