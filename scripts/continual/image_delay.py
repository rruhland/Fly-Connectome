"""CL425. Accelerate the beginning of a learned joint motion to repay sensor delay."""
import numpy as np
from . import pulse_feedback as interface

AGES = (0,3,6)
ROLES = tuple(f'd{d}_a{a}' for d in AGES for a in AGES)


def repay(u,t,age):
    if age==0:
        return u.copy()
    # Advance phase from 0 to age over the available early interval.
    s = np.arange(len(u)+1)
    fraction = np.minimum(1.,s/max(1.,.60*t-age))
    x = np.minimum(len(u),s+age*fraction*(2.-fraction))
    a = np.vstack([np.zeros(5),np.cumsum(u,axis=0)])
    i = np.minimum(x.astype(int),len(u)-1)
    return np.clip(np.diff(a[i]+(x-i)[:,None]*u[i],axis=0),-.8,.8)


def commands(q,u,ref,limits):
    readouts = [interface.quantize(np.array(ref[:5]),limits,repay(u,60*q[2],age)) for age in AGES]
    return np.stack([np.pad(v,((d,0),(0,0)))[:len(u)] for d in AGES for v in readouts])
