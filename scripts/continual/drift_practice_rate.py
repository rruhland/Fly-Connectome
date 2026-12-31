"""CL1983. Learn a rate law and a settled pitch adjustment from public marks."""
import numpy as np

from . import field_rates as rates

# Common direct body response, optical modulation and pre-positioning per axis.
DIM = rates.DIM + 15
TERMS = [0,1,2,5]


def index(gap,offset,active):
    """Estimate lateral motion over 100 ms beginning at the first visible low."""
    n=len(gap)
    if offset.shape!=gap.shape or active.shape!=gap.shape:
        raise ValueError("different observation lengths")
    if gap.shape[1]<11:
        return np.zeros(n),np.zeros(n,bool)
    lane=np.arange(n)
    start=np.argmax(active,axis=1)
    end=np.minimum(gap.shape[1]-4,start+6)
    t=np.arange(gap.shape[1])
    eligible=active & (t[None,:]>=start[:,None]) & (t[None,:]<=end[:,None])
    early=np.where(eligible,gap,np.inf).argmin(axis=1)
    after=early+3
    valid=eligible.any(axis=1)&active[lane,after]&(gap[lane,early]<.085)
    observed=offset[lane,after]-offset[lane,early]
    valid &= np.isfinite(observed)
    return np.where(valid,np.clip(observed/.022,-1.5,1.5),0.),valid


def select(parameters,signal,mode):
    if mode not in ("static","feedback","posture","fixed"):
        raise ValueError(mode)
    p=np.broadcast_to(parameters,(len(signal),DIM))
    gain=p[:,rates.DIM:-3].reshape(-1,3,len(TERMS))
    s=np.zeros_like(signal) if mode in ("static","fixed") else signal
    w=p[:,:rates.DIM].reshape(-1,3,rates.WIDTH).copy()
    w[:,:,TERMS]+=gain*s[:,None,None]*.5
    if mode=="posture":
        z=signal[:,None]
    elif mode=="fixed":
        z=np.ones((len(w),1))
    else:
        z=np.zeros((len(w),1))
    offset=np.rint(np.clip(2.*p[:,-3:]*z,-20.,20.))
    return w.reshape(-1,rates.DIM),offset


def response(w,offset,ref,rate,q,dq,gap,speed):
    # Feedback is calibrated to actual position above the settled reference.
    # The limiting envelope remains relative to the original neutral position.
    x=rates.basis(ref-offset,rate,q,dq,gap,speed)
    want=np.sum(w.reshape(-1,3,rates.WIDTH)*x,axis=-1)
    return rates.bound(want,ref,rate)
