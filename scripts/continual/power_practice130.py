"""CL2130. A different simulated reference envelope. No physical interface."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
from unittest.mock import patch

import numpy as np

from . import lift_bank123 as older,lift_bank123_screen as field
from .lift_bank123 import source,base,bank,delivery,rig,W
from .rebound_practice107_bank import replace

ROOT=Path("artifacts/cl2130_power_practice")
PLAN=ROOT/"PROTOCOL.md"
STEPS=96
HIGH=(16,8)
OLD=(8,4)
MIDDLE=(12,6)
MODES=base.MODES


def body(profile):
    if profile not in (HIGH,OLD,MIDDLE):
        raise ValueError("invalid profile")
    r,a=profile
    text=source.fast.body()
    changes=[
      ("steps=50,outputs=15",f"steps={STEPS},outputs=15"),
      ("8.,z,std::floor((z+4.)*.5)",f"{r}.,z,std::floor((z+{a}.)*.5)"),
      ("rate-4.","rate-"+str(a)+"."),("rate+4.","rate+"+str(a)+"."),
      ("if(mode!=1 && mode!=2)saved=learn;", """
    // Smoothness matters even when approaching expiry. d2q cost in the
    // acceleration path is measured independently of the intended issue.
    out[0]+=.00013*rough+.000025*effort+out[5]-.000027*rough-.000006*effort
       -.45*rough/(50.+effort)-.20*out[5];
    if(mode!=1 && mode!=2)saved=learn;""")]
    for s,t in changes:
        text=replace(text,s,t)
    return text


@lru_cache(maxsize=3)
def native(pair):
    lib=rig.blade.compile_source(body(pair))
    fn=lib.face96_trials
    vec=rig.blade.ARRAY
    fn.argtypes=[vec,vec,ct.c_int,vec,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,
                  ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def run(d,w,mode="carry",trace=False,profile=HIGH):
    with patch.multiple(base,N=STEPS,native=lambda:native(profile)):
        return base.run(d,w,mode,trace)


def draw(seed,n=8,count=4,test=False):
    d=field.crossed(seed,n,count,test=test,stress=test)
    rng=np.random.default_rng([seed,130])
    z=d.config
    # Give the desk pitch case half the practice. Keep unbiased comparisons
    # between elastic responses and material types.
    z[:,2]=rng.choice([0,1,2,2,2,2,3,4],size=n)
    gap=d.p[:,:,117]
    height=rng.uniform(.184,.278,(n,1))+rng.choice([0.,0.,.150],size=(n,1))
    if test:
        height+=rng.uniform(-.012,.026,(n,1))
    gap[:]=height+gap-gap.mean(axis=1,keepdims=True)
    # Age and host jitter have been applied by the original observer. Extend
    # using a second noise sequence under a common delivery age.
    c=d.lens
    end=c[:,:,:STEPS-50].copy()
    q=rng.uniform(-.002,.002,end[...,1].shape)
    end[...,1]+=50/30.+q
    end[...,0]=np.where(end[...,0]>0,np.clip(end[...,0]-np.rint(600*q),9,60),0.)
    end[...,0][end[...,1]+.00481>np.arange(50,STEPS)/30.]=0.
    end[...,[2,3,6]]=rng.normal(0.,1.,end[...,[2,3,6]].shape)
    return type(d)(d.p,d.k,d.config,np.concatenate([c,end],axis=2))


def materials(files):
    files.update({PLAN,Path(__file__),Path(field.__file__)})
    return older.load(files)[0][1].copy()


def projection(want,ref,rate,pair):
    if pair not in (HIGH,OLD,MIDDLE):
        raise ValueError("bad simulated limits")
    cap,step=pair
    def room(x):
        return np.minimum(cap,np.minimum(x,np.floor((x+step)*.5)))
    lo=np.maximum(-room(34.+ref),rate-step)
    hi=np.minimum(room(34.-ref),rate+step)
    return np.clip(np.rint(want),lo,hi)


def scope(profile):
    from . import field_rates
    return patch.object(field_rates,"bound",lambda a,b,c:projection(a,b,c,profile))
