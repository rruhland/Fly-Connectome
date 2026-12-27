"""CL1914. Learn individual continuous multijoint readouts before pooling decisions."""
import numpy as np

K = 25


def features(t):
    t = np.asarray(t,float)
    if not np.isfinite(t).all():
        raise ValueError("Expected finite phases")
    return np.exp(-.5*((t[...,None]-(np.arange(K)-5.))/.93)**2)/2.33


def fit(teacher, w):
    # Regress a generic rate function on dense samples of a single practice teacher.
    h = 5.
    t = np.arange(-5.,20.,.1)
    query = np.broadcast_to(np.asarray(w,float),(10,len(w)))
    rate = np.stack([teacher.rates(25,h-j*.1,query[:1])[0] for j in range(10)],1).reshape(-1,3)
    x = features(t)
    return np.linalg.solve(x.T@x+.02*np.eye(K),x.T@rate)


def issue(x,h,at,w):
    x,w = np.asarray(x,float),np.asarray(w,float)
    if x.ndim!=2 or x.shape[1]!=35 or w.ndim!=3 or w.shape[1:]!=(K,3) or not 0<=at<=len(x):
        raise ValueError("Missing coefficients or observation index")
    if not np.isfinite(w).all():
        raise ValueError("Expected finite weights")
    y = np.repeat(x[None],len(w),axis=0)
    f = features(np.arange(at,len(x))-h)
    a = y[:,at:,2:].reshape(len(w),len(x)-at,3,11)
    a[:] = 0
    a[:,:,:,0] = f@w
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = -2.56
    return y
