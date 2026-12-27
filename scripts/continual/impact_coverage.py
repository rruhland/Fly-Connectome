"""CL1926. Learn a smooth rate residual on the arm's existing observation loop."""
import numpy as np

CENTERS = np.arange(-7.,5.,2.)
SIZE = 2*len(CENTERS)+3


def apply(prior,h,w):
    x,w = np.asarray(prior,float),np.asarray(w,float)
    if x.ndim!=2 or x.shape[1]!=35 or w.ndim!=2 or w.shape[1]!=SIZE:
        raise ValueError("Expected a rate stream and parameter vectors")
    if not np.isfinite(w).all() or not np.isfinite(h):
        raise ValueError("Nonfinite input")
    f = np.exp(-.5*((np.arange(len(x))[:,None]-h-CENTERS)/1.5)**2)/1.85
    out = np.repeat(x[None],len(w),axis=0)
    a = out[:,:,2:].reshape(len(w),len(x),3,11)
    n = len(CENTERS)
    a[:,:,:,0] += (w[:,:n]@f.T)[:,:,None]
    a[:,:,:,1] += (w[:,n:2*n]@f.T)[:,:,None]
    a[:,:,:,3] += w[:,-3,None,None]
    a[:,:,:,6] += w[:,-2,None,None]
    a[:,:,:,7] += w[:,-1,None,None]
    return out


def reward(margin, low, high, broad):
    """Learn across paired physical scores, expose only the learned weights."""
    if margin.shape!=low.shape or high.shape!=low.shape or low.ndim!=2 or len(low)!=2:
        raise ValueError("Expected opportunity-matched rewards")
    take = slice(None) if broad else slice(1,None)
    safe = (margin[take]/15.).clip(-1.5,1.3)
    level = 2.5*(low[take]>=1)+.7*(high[take]>=1)+.75*low[take]+.28*high[take]
    return level.mean(0)+.67*safe.min(0)+.18*safe.mean(0)
