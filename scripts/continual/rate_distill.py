"""CL1944. Distill realized pitch rates, then practice with or without memory."""
import numpy as np

CENTERS = np.arange(-7.,12.,2.)
N = len(CENTERS)
SIZE = 6*N


def basis(n,h):
    return np.exp(-.5*((np.arange(n)[:,None]-h-CENTERS)/1.24)**2)/1.55


def imitate(records):
    rows,targets = [],[]
    for h,u in records:
        rows.append(basis(len(u),h))
        targets.append(u)
    x,y = np.vstack(rows),np.vstack(targets)
    w = np.linalg.solve(x.T@x+.20*np.eye(N),x.T@y)
    return np.r_[w.T.ravel(),np.zeros(3*N)]


def apply(x,h,w,previous):
    if previous.shape!=(len(w),3) or w.shape!=(len(previous),SIZE):
        raise ValueError("Expected one rate field and earlier observation per activation")
    if not np.isfinite(h) or not np.isfinite(previous).all() or not np.isfinite(w).all():
        raise ValueError("Nonfinite observation or weight")
    f = basis(len(x),h)
    # Three axis-specific fields, current online response and two carried terms.
    z = w.reshape(len(w),6,N)@f.T
    y = np.repeat(x[None],len(w),axis=0)
    a = y[:,:,2:].reshape(len(w),len(x),3,11)
    a[:] = 0.
    a[:,:,:,0] = (z[:,:3].transpose(0,2,1)+z[:,4,:,None]*previous[:,None,:]
                   +z[:,5,:,None]*previous.mean(1)[:,None,None])
    a[:,:,:,1] = z[:,3,:,None]
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = -2.56
    return y
