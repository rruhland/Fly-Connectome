"""CL439. Align demonstration retrieval with an earlier part of a descending arc."""
import numpy as np
from . import motion_attention as motor,pulse_feedback as interface

ROLES = ('original','earlier','time','state','double')


def low(q):
    return q[1]<1. and q[5]<0.


def key(q,role):
    out = q.copy()
    if not low(q) or role=='original':
        return out
    dt = (4 if role=='double' else 2)/60
    if role!='time':
        out[0] -= q[3]*dt
        out[1] -= q[5]*dt+4.905*dt*dt
        out[5] += 9.81*dt
    if role!='state':
        out[2] -= dt
    return out


def read(train,q,ref,limits):
    return np.stack([interface.quantize(np.asarray(ref)[:5],limits,
        motor.recall(*train,key(q,k),'small')) for k in ROLES])
