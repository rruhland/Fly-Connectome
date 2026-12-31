"""CL2059. Transfer a revised stroke to the already moving arm."""
import numpy as np

from . import rival_clear47 as support, rival_window_live as center
from . import rival_lattice as prior

K=4


def smooth(x):
    a=np.clip(x,0.,1.)
    return a*a*(3.-2.*a)


def handover(old,new,span):
    """Rate-space cubic reaches the revised displacement with no endpoint error."""
    if np.array_equal(old,new):
        return old
    n=np.clip(span-3.2-K,5.,30.)
    initial=(old[:K]-new[:K]).sum(axis=0)
    speed=old[K-1]-new[K-1]
    t=np.minimum(np.arange(len(old)-K+1)/n,1.)
    error=(1.-smooth(t))[:,None]*initial+(n*t*(1.-t)**2)[:,None]*speed
    out=new.copy()
    out[:K]=old[:K]
    out[K:]=np.clip(out[K:]+np.diff(error,axis=0),-.8,.8)
    return out


def trust(f,g):
    # Discrepancies substantially greater than the typical contact window.
    phase=abs(f[2]-g[2])*60.
    lateral=abs(f[0]-g[0])
    vertical=abs(f[1]-g[1])
    return smooth(max((phase-1.2)/3.5,(lateral-.023)/.046,(vertical-.018)/.060))


def valid(f,g):
    return (np.isfinite(g).all() and f[0]*g[0]>0 and .06<abs(g[0])<.49
            and .76<g[1]<1.19 and .23<g[2]<.61)


def read(library,strike,limits,b,ref,f):
    z,_=library(f)
    inner=1.-smooth((abs(f[0])-.16)/.05) if strike is not None else 0.
    if inner>0. and 10.<z[10]<40.:
        fast=1.-smooth((f[2]-.37)/.065)
        z=prior.transform(f,z,inner*fast*strike.offset)
    tape=prior.motion.approach(z,ref,limits,lag=1.5)
    if inner>0. and 9.<z[10]<41.:
        amount=inner*center.actor.Memory().weight(f)
        tape=center.actor.command(tape,z,limits[0],strike.speed,amount,np.sign(f[0]),brief=True)
    return z,tape


def create(library,strike,limits,b,ref,f,g,all_changes=False):
    z,a=read(library,strike,limits,b,ref,f)
    if not valid(f,g):
        return a
    weight=1. if all_changes else trust(f,g)
    if not weight:
        return a
    y,tape=read(library,strike,limits,b,ref,f+(g-f)*weight)
    return handover(a,tape,y[10])


class Floor(support.Support):
    """Start bounded support on a descending measured path a little earlier."""
    def __init__(self, model, limits, previous, role="rim"):
        super().__init__(model,limits,previous,role)
        shift=self.base.shift
        self.base.shift=shift-np.array([0.,0.,.004])
