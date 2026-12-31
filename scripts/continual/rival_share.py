"""CL2013. Reuse a still-evolving readout in a second family of joint drives."""
import numpy as np
from . import packet_revision as optics, rival_pressure_live as motor

OPTIONS=("fixed","shared","unit","opposite","time","lateral","height","twice","fast","clock")
MODES=("shared","unit","time","lateral","height","twice","fast","clock")
K=4


def update(f,initial,now,evidence,method):
    delta,weight=optics.change(initial,now)
    gain=weight*evidence
    if method=="fixed":
        return np.array(f)
    if method=="unit":
        gain=weight
    if method=="opposite":
        gain=-gain
    if method in ("twice","fast","clock"):
        gain*=2.
    if method in ("clock","time"):
        delta*=np.array([0,0,1,0,1,0])
    elif method in ("lateral","fast"):
        delta*=np.array([1,0,0,1,0,0])
    elif method=="height":
        delta*=np.array([0,1,0,0,0,1])
    if method not in MODES and method!="opposite":
        raise ValueError(method)
    result=np.asarray(f)+np.clip(gain,-1.,1.)*delta
    if (not np.isfinite(result).all() or result[0]*f[0]<=0 or
        not (.06<abs(result[0])<.49 and .76<result[1]<1.19 and .23<result[2]<.61)):
        return np.array(f)
    return result


def smooth(tape,other,span):
    # Pay only the displacement difference in already issued rates.
    # A 3-frame crossfade avoids an instantaneous change of velocity.
    delta=other-tape
    end=int(np.clip(round(span)-6,K+4,len(tape)-1))
    d=delta.sum(0)
    delta[:K]=0.
    delta[K:K+2]*=np.array([.25,.75])[:,None]
    bump=np.sin(np.pi*(np.arange(end-K)+.5)/(end-K))**2
    delta[K:end]+=(bump/bump.sum())[:,None]*(d-delta.sum(0))
    return np.clip(tape+delta,-.8,.8)


def new_drive(library,pressure,courtlimits,kind,bridge,ref,f):
    z=motor.origin(library.wide,f,ref,library.normal,kind,bridge)
    return z,pressure[0].commands(f,z,ref,courtlimits,pressure[1])


def answer(f,updated,models,limits,b,tape):
    if np.array_equal(f,updated):
        return tape
    z,other=new_drive(*models,limits,b["original"],b["bridge"],np.asarray(b["ref"]),updated)
    return smooth(tape,other,z[10])
