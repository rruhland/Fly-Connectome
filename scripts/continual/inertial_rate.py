"""CL1918. Continuous recurrence for all active decisions from a single public timing cue."""
import numpy as np

N = 16
SIZE = 2*N+3


def basis(n,h):
    if n<0 or not np.isfinite(h):
        raise ValueError("Expected activation time estimate")
    t = np.arange(n)-h
    return np.exp(-.5*((t[:,None]+8.-1.65*np.arange(N))/1.27)**2)/1.9


def control(x,h,w):
    x,w = np.asarray(x,float),np.asarray(w,float)
    if x.ndim!=2 or x.shape[1]!=35 or w.ndim!=2 or w.shape[1]!=SIZE or not np.isfinite(w).all():
        raise ValueError("Unexpected rate format")
    f = basis(len(x),h)
    out = np.zeros((len(w),*x.shape))
    out[:,:,:2] = x[None,:,:2]
    a = out[:,:,2:].reshape(len(w),len(x),3,11)
    a[:,:,:,0] = (w[:,:N]@f.T)[:,:,None]
    a[:,:,:,1] = (w[:,N:2*N]@f.T)[:,:,None]
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = (w[:,-3,None,None]-.32)*8.
    a[:,:,:,5] = w[:,-2,None,None]
    a[:,:,:,6] = w[:,-1,None,None]
    return out
