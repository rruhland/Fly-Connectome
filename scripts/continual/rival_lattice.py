"""CL1976. Compact joint-space variations about a stored stroke family."""
import numpy as np
from . import posture_reserve as motion

SCALE = np.array([.033,.032,.042,.042,.070,.006,.006,.006,.008,.004,.38])


def transform(f,code,z):
    direction = np.sign(f[0])
    axis = [direction,1.,1.,1.,direction]
    return code+np.array([*axis,*axis,1.])*SCALE*z


def issue(z,code,ref,f,limits):
    return motion.approach(transform(f,code,z),ref,limits,lag=1.5)


def fields(rng):
    eye = np.eye(11)
    noise = np.clip(rng.standard_normal((20,11)),-2.,2.)*.80
    return np.vstack((np.zeros((1,11)),eye,-eye,noise,-noise))
