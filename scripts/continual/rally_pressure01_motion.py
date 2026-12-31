"""CL2101. One public transition into a joint position and terminal rate."""
import numpy as np
from . import rally_shift82 as inverse


def rates(z,f,k,ref,previous,limits,lag):
    step,lo,hi=limits
    t=np.clip(f[2]*60.+z[10]-k,7.,44.-k)
    target=z.copy()
    target[10]+=inverse.K-k
    if lag is not None:
        target=lag.adjust(target,f,ref)
    speed=target[5:10]
    initial=previous*step
    w=np.arange(47-k)
    u=(target[:5]-ref-3.*speed-initial)/(t-4.)
    rise=inverse.ramp(w,2.)
    meet=inverse.ramp(w-t+5.,4.)
    desired=(ref+(w-rise)[:,None]*initial+(rise-meet)[:,None]*u+
             (meet-inverse.ramp(w-t-1.,4.))[:,None]*speed)
    return np.clip(np.diff(np.clip(desired,lo,hi),axis=0)/step,-.8,.8)
