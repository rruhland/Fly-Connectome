"""CL1932. Control the rest of the motion from current public observations."""
import numpy as np
from . import joint_surplus as learned, rebound_curve as camera

SIZE = 2*learned.source.N+4


def sample(detections,frames):
    for j,d in enumerate(detections):
        if not d["gate"]["verified"]:
            continue
        first = camera.lesson(camera.contacts(detections[:j+1])[:1])
        if first:
            t = d["gate"]["read"]
            cut = next((i for i,s in enumerate(frames) if s["i"]/30.>=t-1.e-10),len(frames))
            return cut,first["r"],first["u"]*first["r"]
    return len(frames),None,None


def recover(prior,h,cut,level,speed,w):
    if w.ndim!=2 or w.shape[1]!=SIZE or not np.isfinite(w).all():
        raise ValueError("Need one feedback vector per readout")
    if level is None or level<.58:
        return np.repeat(prior[None],len(w),axis=0)
    if not np.isfinite([level,speed]).all():
        raise ValueError("Need an optical reading")
    y = learned.rates(prior,h,cut,w[:,:-3])
    y[:,cut:,4::11] += w[:,None,-3,None]
    y[:,cut:,7::11] += w[:,None,-2,None]
    phase = np.arange(cut,len(prior))-h
    cue = np.clip((speed-1.22)/.12,-1.5,1.5)*np.exp(-.5*((phase-2.)/3.5)**2)
    y[:,cut:,2::11] += w[:,None,-1,None]*cue[None,:,None]
    return y
