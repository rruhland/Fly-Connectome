"""CL420. Traverse the same retrieved path with different terminal speeds."""
import numpy as np
from . import pulse_feedback as interface

SETTINGS = [(p,d) for p in (1.,.5,1.5) for d in (0.,-1.5,1.5)]
ROLES = [f'{p:g}x{d:+g}' for p,d in SETTINGS]


def phase(t,T,p,d):
    # Quadratic interpolation with s(0)=0, s(T)=T+d, s'(T)=p.
    return T+d+p*(t-T)+(p-1.-d/T)*np.minimum(t-T,0.)**2/T


def tempo(u,T,p,d):
    if p==1. and d==0.:
        return u.copy()
    x = np.clip(phase(np.arange(len(u)+1),T,p,d),0.,len(u))
    x[0] = 0.
    assert np.min(np.diff(x))>=0.
    y = np.vstack([np.zeros(u.shape[1]),np.cumsum(u,axis=0)])
    i = np.minimum(x.astype(int),len(u)-1)
    interp = y[i]+(x-i)[:,None]*u[i]
    return np.clip(np.diff(interp,axis=0),-.8,.8)


def commands(q,u,ref,limits):
    return np.stack([interface.quantize(np.asarray(ref)[:5],limits,tempo(u,60*q[2],p,d)) for p,d in SETTINGS])
