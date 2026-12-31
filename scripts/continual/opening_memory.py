"""CL1942. Store the response to the beginning of the last chosen movement."""
import numpy as np

CENTERS = np.arange(-7.,5.,2.)
SIZE = 3*len(CENTERS)


def read(enc,written):
    """Encoder offsets and issued targets in counts relative to the initial reads."""
    if enc.shape!=written.shape or enc.ndim!=2 or enc.shape[1]!=3:
        raise ValueError("Expected three pitch axes per sample")
    if not np.isfinite(enc).all() or not np.isfinite(written).all():
        raise ValueError("Invalid observations")
    # Ambiguous standstill is a neutral observation. Bound near-zero writes.
    norm = np.maximum(np.abs(written),5.)
    return np.clip((enc*np.sign(written)/norm-.40)/.23,-1.5,1.5)*(abs(written)>=5.)


def apply(x,h,w,previous):
    if w.shape!=(len(previous),SIZE) or previous.shape!=(len(w),3):
        raise ValueError("Expected a previous or neutral sample per movement")
    f = np.exp(-.5*((np.arange(len(x))[:,None]-h-CENTERS)/1.5)**2)/1.85
    base,own,all_axes = (a@f.T for a in np.split(w,3,axis=1))
    delta = (base[:,:,None]+own[:,:,None]*previous[:,None,:]
             +all_axes[:,:,None]*previous.mean(1)[:,None,None])
    y = np.repeat(x[None],len(w),axis=0)
    y[:,:,2::11] += delta
    return y
