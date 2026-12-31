"""CL1983. A small change to the equilibrium of a direct motor, in simulation."""
import numpy as np
from . import field_rates


def incline(start,end,steps=24):
    if steps<18:
        raise ValueError("too little time for a change")
    t=np.arange(1,steps+1)/steps
    ramp=t*t*(3.-2.*t)
    return np.rint(start[:,None,:]+ramp[None,:,None]*(end-start)[:,None,:])


def move(w,offset,ref,rate,q,change,gap,speed):
    # Center the readout on the observed settled posture. Keep the absolute
    # and local bounds. Either one can require braking.
    relative = ref-offset
    x=field_rates.basis(relative,rate,q,change,gap,speed)
    want=np.sum(w.reshape(-1,3,field_rates.WIDTH)*x,axis=-1)
    return field_rates.bound(field_rates.bound(want,relative,rate),ref,rate)
