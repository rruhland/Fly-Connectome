"""CL1881. Signed direct movement readout. No grading or simulated conditions."""
import numpy as np

# Linearized change in mm per radian in the public Ready calibration.
J = np.array([[227.091386,112.848868,-1.771991],
              [-282.783890,-309.565697,-237.981577]])
STEP = 360./4096.
N = 6


def dose(phase):
    u = np.clip(1.-phase,0.,1.)
    return np.column_stack([u,4*u*(1.-u),np.sin(2*np.pi*u)*u])


def apply(x,start,basis,weights,sign,snapshot=None):
    w = np.asarray(weights)
    if w.ndim!=3 or w.shape[1:]!=(3,N) or sign not in (-1,0,1):
        raise ValueError("Expected signed depth and one response per pitch joint")
    y = np.repeat(x[None],len(w),axis=0)
    if start is not None and sign:
        d = y[:,start:,2:].reshape(len(w),-1,3,11)
        d[...,0] += sign*np.einsum("tk,bak->bta",basis,w[:,:,:3])
        z = sign*basis[None,:,0,None,None]*w[:,None,:,3:]
        if snapshot is not None:
            d[...,0] += z[...,0]*np.clip((np.asarray(snapshot)-.45)/.32,-1.5,1.5)
        else:
            d[...,1] += z[...,0]
        d[...,2:4] += z[...,1:]
    return y


def command(e,w,sign,snapshot=None):
    j = e["switch"]
    basis = None if j is None else dose(e["cycle"][:,0])
    return apply(e["x"],j,basis,w,sign,snapshot)


def target(x):
    # Columns are a pitch-joint delta in degrees. Return depth and height in mm.
    return np.deg2rad(x)@J.T
