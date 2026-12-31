"""Steady vertical motion diagnostic only. Does not train, issue or simulate a return."""
from pathlib import Path
from functools import lru_cache
from time import process_time
import ctypes as ct
import json
import subprocess
import tempfile

import numpy as np

from . import wrist_clock79 as wrist, return_cycle65_bank as bank
from .return_cycle65_bank import prior, field

ROOT=Path("artifacts/cl2083_lift_budget")
PLAN=ROOT/"PROTOCOL.md"
OUT=ROOT/"summary.json"
TAPE=ROOT/"cycles.npz"
CPP=Path(__file__).with_suffix(".cpp")
ACT=Path(wrist.__file__).with_suffix(".hpp")
BODIES=Path("artifacts/cl2079_wrist_clock/bodies.json")
PERIODS=range(5,11)
E=(.56,.60,.65,.70,.75,.80,.85)
NAMES=("rigid","A","B","C","D")


@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/"lift.so"
        subprocess.run(["c++",*field.FLAGS,str(CPP),"-o",str(lib)],check=True)
        obj=ct.CDLL(str(lib))
    vec=np.ctypeslib.ndpointer(np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    obj.best83.argtypes=[vec,ct.c_int,vec]
    obj.best83.restype=ct.c_double
    obj.motion83.argtypes=[vec,vec,ct.c_void_p,vec,ct.c_int,vec]
    obj.motion83.restype=None
    return obj


def optimize(c):
    c=np.require(c,dtype=float,requirements="AC")
    if c.ndim!=2 or not (2<=len(c)<=10) or c.shape[1]!=2 or not np.isfinite(c).all():
        raise ValueError("invalid period or impulse weights")
    path=np.empty(len(c))
    return native().best83(c,len(c),path),path


def blades():
    x=np.zeros((4,9))
    x[:,4]=np.arange(4)
    x[:,6]=.7
    p=prior.sample.fitted.parameters(x,np.tile([0.,0.,.2],(4,1)),np.zeros((4,3)))
    rigid=p[0].copy()
    rigid[[130,135]]=0.
    z=np.vstack([rigid,p])
    np.testing.assert_array_equal(z[:,:31],np.tile(z[0,:31],(5,1)))
    return dict(zip(NAMES,z,strict=True))


def tangent(p):
    # Vertical translation in metres per count at Ready.
    a=-np.cumsum(p[1:4])
    x=p[15:26:4]
    y=p[[17,21,25]].copy()
    y[-1]+=p[27]*np.sin(p[4])+p[29]*np.cos(p[4])
    t=y*np.sin(a)-x*np.cos(a)
    return field.STEP*np.cumsum(t[::-1])[::-1]


def coefficients(tangent,kernel,n):
    # End-minus-start of interval n-1. Earlier increments may be from a
    # previous cycle. Beyond the last knot the settled term cancels.
    impulse=np.diff(kernel[:2],axis=-1,prepend=0.)
    weights=np.zeros((3,n,2))
    for j in range(impulse.shape[-1]):
        weights[:,(-1-j)%n,:]+=30.*tangent[:,None]*impulse[:,:,j].T
    return weights


def best(tangent,k,n):
    w=coefficients(tangent,k,n)
    scores,axes=zip(*(optimize(c) for c in w))
    return np.array(scores),np.array(axes).T


def targets(rates,reps=25):
    raw=rates.cumsum(axis=0)
    origin=-np.rint(.5*(raw.min(axis=0)+raw.max(axis=0)))
    d=rates[-1]
    before=np.sign(d)*np.maximum(0.,abs(d)-4)
    stop=origin-d-before
    prefix=np.rint(np.arange(1,13)[:,None]/12.*stop)
    prelude=np.vstack([prefix,stop,stop+before,origin])
    u=np.vstack([prelude,np.tile(raw+origin,(reps,1))])
    delta=np.diff(u,axis=0,prepend=np.zeros((1,3)))
    acc=np.diff(delta,axis=0,prepend=np.zeros((1,3)))
    assert (np.abs(u)<=34).all() and (np.abs(delta)<=8).all() and (np.abs(acc)<=4).all()
    assert (delta[-len(rates):]==rates).all() and not np.any(rates.sum(axis=0))
    return u


def motion(p,k,u,body=None):
    p,k,u=[np.require(d,dtype=float,requirements="AC") for d in (p,k,u)]
    if p.shape!=(192,) or k.shape!=(3,3,11) or u.ndim!=2 or u.shape[1]!=3 or not len(u):
        raise ValueError("malformed replay")
    if any(not np.isfinite(a).all() for a in (p,k,u)) or (abs(u)>34).any():
        raise ValueError("targets or model")
    if body is not None:
        body=wrist._law(body)
        if not any(np.array_equal(body,b) for b in wrist.bodies().values()):
            raise ValueError("unsupported clock")
    result=np.empty((len(u),22,12))
    native().motion83(p,k,None if body is None else body.ctypes.data,u,len(u),result)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite simulation")
    return result


def requirements(n):
    incoming=9.81*n/60.
    return dict(hz=30./n,speed=incoming,height=incoming**2/(2.*9.81),
                required={str(e):incoming*(1.-e)/(1.+e) for e in E})


def measure(trace,n):
    # All dense intervals overlapping a ±10 ms window must deliver the lift.
    t=trace[-3*n:].reshape(-1,12)
    center=t[n*22-1,0]+np.arange(20*n)/600.
    rise=t[:,4]
    velocity=t[:,5]
    tilt=np.rad2deg(np.arccos(np.clip(t[:,10],-1.,1.)))
    left,right=t[:-1,0],t[1:,0]
    window=(left[None]<center[:,None]+.010-1e-9)&(right[None]>center[:,None]-.010+1e-9)
    values=np.min(np.where(window,velocity[1:],np.inf),axis=1)
    i=np.argmax(values)
    middle=slice(n*22,n*44)
    peak=velocity[middle].max()
    # Frame .21 and .96 insert extra sampling points. The average over
    # the last interval must use time weights.
    dt=np.diff(t[-23:,0])
    nominal=float(rise[-22:]@dt*30.)
    need=requirements(n)["speed"]
    return dict(peak=float(peak),robust=float(values[i]),phase=float(i/600.),
                pitch=float(np.max(tilt[middle])),base=nominal,
                span=float(np.ptp(t[middle,7])),after=float(np.max(abs(t[-22*n:,7]-t[middle,7]))),
                threshold=[float((need-v)/(need+v)) for v in (peak,values[i])])


def run():
    t=process_time()
    tools=blades()
    slope=tangent(tools["rigid"])
    kernels=prior.kernels()
    laws=wrist.bodies()
    data={}
    cycles={}
    for n in PERIODS:
        ideal,rates=best(slope,kernels[0],n)
        u=targets(rates)
        cycles[f"commands_{n}"]=u
        results={}
        for name,p in tools.items():
            rows={}
            for method,law in (("signed",None),("coupled",laws["coupled"])):
                states=motion(p,kernels[0],u,law)
                rows[method]=measure(states,n)
                cycles[f"{name}_{n}_{method}"]=states[-3*n:]
            results[name]=rows
        varied={k:measure(motion(tools["rigid"],kernels[0],u,v),n) for k,v in laws.items()}
        for label,k in zip(("early","late"),kernels[1:],strict=True):
            varied[label]=measure(motion(tools["rigid"],k,u),n)
            varied[label]["own"]=float(best(slope,k,n)[0].sum())
        x=results["rigid"]
        data[n]=dict(ideal=float(ideal.sum()),contribution=ideal.tolist(),returns=requirements(n),
                     blades=results,variations=varied)
        print(n,round(ideal.sum(),3),*[np.round([z["peak"],z["robust"],*z["threshold"]],3)
                      for z in x.values()],flush=True)
    paths=bank.sources()|{PLAN,CPP,Path(__file__),ACT,BODIES,TAPE,
                          Path(wrist.__file__),Path(wrist.__file__).with_suffix(".cpp")}
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**cycles)
    with OUT.open("x") as f:
        json.dump(dict(slope=slope.tolist(),cycles=data,cpu=process_time()-t,
                       pins=prior.delivery.pins(paths)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
