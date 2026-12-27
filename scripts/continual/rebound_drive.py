"""CL1871. Current optical phase and direct joint feedback. No scoring or simulator."""
import math
import numpy as np

N = 14


def clock(frames,freeze=False):
    phase = last = period = None
    rows = []
    for j,t in enumerate(frames):
        e,obs = t["effect"],t["obs"]
        r = e["request"]
        now = obs["now"]+.5
        if phase is None:
            if e["n"]!=1 or e["ratio"] is None or not r:
                continue
            start = j
            entry = now
            period = np.clip(-60.*r["incoming"]/9.81,6.,12.)
            phase = 30*(now-r["time"])/period
        else:
            update = 30.*(now-last)/period
            if r and not freeze:
                duration = np.clip(-60.*r["incoming"]/9.81,6.,12.)
                diff = 30*(now-r["time"])/duration-(phase+update)
                update += .25*(diff-math.floor(diff+.5))
                period += .25*(duration-period)
            phase += min(1/8,max(1/12,update))
        last = now
        rows.append((phase,period,math.exp(-6*(now-entry))))
    return (start,np.array(rows)) if rows else (None,np.empty((0,3)))


def basis(clock,mode):
    phase, period, transition = clock.T[:, :, None]
    angle = 2*np.pi*phase
    cosine, sine = np.cos(angle),np.sin(angle)
    z = (period-9.)/3.
    if mode not in ("alternate","common","removed"):
        raise ValueError(mode)
    # Contrasting motion of the two outer joints and elbow. Average is zero.
    contrast = np.asarray([.5,-1.,.5])*(mode!="removed")
    beat = angle*(.5 if mode=="alternate" else 1.)
    return np.stack(np.broadcast_arrays(
        np.ones_like(angle),transition,cosine,sine,z*cosine,z*sine,
        np.cos(beat)*contrast,np.sin(beat)*contrast,transition*cosine),axis=2)


def control(x,j,b,w):
    w = np.asarray(w)
    if w.ndim!=2 or w.shape[1]!=N:
        raise ValueError("Wrong rate model shape")
    out = np.repeat(x[None],len(w),axis=0)
    if j is not None:
        c = out[:,j:,2:].reshape(len(w),-1,3,11)
        c[:,:,:,0] += np.einsum("taj,bj->bta",b,w[:,:9])
        c[:,:,:,1:4] += w[:,None,None,9:12]
        c[:,:,:,5:7] += w[:,None,None,12:14]
    return out
