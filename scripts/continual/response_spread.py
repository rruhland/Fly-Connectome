"""CL1207. Learn bounded-duration deviations from a simulated joint response."""
import numpy as np
from .cross_axis import STEP

RIDGE = (2*STEP/.10)**2


def features(commands):
    u = np.asarray(commands,float)
    if u.ndim!=2 or u.shape[1]!=3 or not len(u) or not np.isfinite(u).all():
        raise ValueError('Expected three finite command channels')
    delta = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(delta,((9,0),(0,0))),8,axis=0)[:len(u),:,::-1]


def fit(samples,local=False):
    x = np.concatenate([features(u) for u,q,base in samples]).reshape(-1,24)
    y = np.concatenate([q-base for u,q,base in samples])
    w = np.zeros((24,3))
    for j in range(3):
        cols = slice(8*j,8*j+8) if local else slice(None)
        a = x[:,cols]
        w[cols,j] = np.linalg.solve(a.T@a+np.eye(a.shape[1])*RIDGE,a.T@y[:,j])
    return w


def apply(w,u,base):
    return base+features(u).reshape(-1,24)@w
