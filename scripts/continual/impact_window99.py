"""Can a second upward movement arrive in time? Offline physics teacher only."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import measured_posture90_panel as previous
from .measured_posture90_panel import trial,play,delivery,c
from .joint_clock87 import blade

ROOT=Path("artifacts/cl2099_impact_window")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_suffix(".cpp")
N=24
ROUNDS=56
FIELD=trial.rig
MODES={"coupled":("coupled",4),"shared":("shared",4),"stress":("shared",8)}
LOCK=ROOT/"PRACTICE.md"


@lru_cache(maxsize=1)
def kernel():
    fn=blade.compile_source(FIELD.source()+"\n"+CPP.read_text()).teacher99
    fn.argtypes=[ct.c_void_p,blade.ARRAY,ct.c_int,ct.c_int,ct.c_double,blade.ARRAY,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def origin(p,k,cfg,t):
    world=FIELD.Court(p,k,np.zeros(3),**cfg)
    if t:
        dense=world.advance(np.zeros((1,t,5)),dense=True)
        assert not np.any(dense[...,c.CLOSING])
    return world


def evaluate(world,u,slew,tape=False):
    rate=np.require(u,dtype=float,requirements="CA")
    if (rate.ndim!=3 or not 0<len(rate)<10000 or not 1<=rate.shape[1]<=60 or
            rate.shape[-1]!=3 or slew not in (4,8) or not np.isfinite(rate).all()):
        raise ValueError("invalid motion probes")
    y=np.zeros((len(u),20))
    z=np.empty(u.shape) if tape else None
    code=kernel()(world.mem.ctypes.data,rate,len(rate),rate.shape[1],slew,y,
                  z.ctypes.data if tape else None)
    if code or not np.isfinite(y).all():
        raise ArithmeticError(code)
    return y if not tape else (y,z)


def proposals(rng,mu,sd,round):
    # Alternative rates share a smooth common direction and independent refinements.
    raw=rng.standard_normal((N,len(mu)+2,4))
    x=.25*(raw[:,:-2]+2.*raw[:,1:-1]+raw[:,2:])
    delta=(x[:,:,:3]+.87*x[:,:,3:])*sd
    out=mu[None]+delta
    if round in (0,1,2,3,4,5):
        out[:N//3]=delta[:N//3]*1.35
    return out


def fit(world,archive,start,end,slew,seed):
    rng=np.random.default_rng(seed)
    base=archive[start:end,1:4]
    orig=np.diff(base,axis=0,prepend=np.zeros((1,3)))
    score,check=evaluate(world,orig[None],slew,True)
    np.testing.assert_array_equal(check[0],base)
    best=orig.copy()
    floor=score[0]
    merit=floor[0]
    mu=orig.copy()
    sd=np.full_like(mu,6.,dtype=float)
    trend=[]
    for k in range(ROUNDS):
        if k==ROUNDS//2:
            mu=best.copy()
            sd=np.full_like(mu,4.,dtype=float)
        candidates=proposals(rng,mu,sd,k)
        y=evaluate(world,candidates,slew)
        order=np.argsort(-y[:,0])
        elite=candidates[order[:6]]
        mu=.78*elite.mean(axis=0)+.22*mu
        sd=np.clip(.40*sd+.60*elite.std(axis=0),1.05,9.)
        winners=np.lexsort((y[:,0],y[:,1]))
        j=winners[-1]
        if (y[j,1],y[j,0])>(floor[1],merit):
            best=candidates[j].copy()
            merit=y[j,0]
            floor=y[j]
        if k%4==3:
            trend.append((k,int(floor[1]),round(float(merit),5)))
    value,tape=evaluate(world,best[None],slew,True)
    np.testing.assert_array_equal(value[0],floor)
    new=np.zeros_like(archive)
    new[start:end,1:4]=tape[0].astype(int)
    new[end:]=new[end-1]
    return dict(base=score[0].tolist(),best=floor.tolist(),command=new.tolist(),trend=trend)


def run(name):
    t=process_time()
    model,slew=MODES[name]
    src=previous.ROOT/f"{model}-0.json.gz"
    before=delivery.read(src)
    assert delivery.pins(map(Path,before["pins"]))==before["pins"]
    records=before["groups"]["neutral"]
    files=FIELD.sources()|{PLAN,LOCK,CPP,src,Path(__file__),Path(previous.__file__),
                            Path(trial.__file__),Path(previous.bank.__file__)}
    out=[]
    for i in range(8):
        p,k,_,cfg=previous.source(model,i)
        for j,x in enumerate(p):
            r=records[i*8+j]
            assert (i,j)==(r["i"],r["j"])
            if not r["active"]:
                out.append(None)
                continue
            first=origin(x,k,cfg,r["start"])
            data=fit(first,np.asarray(r["command"]),r["start"],r["end"],slew,209900+8*i+j)
            assert data["base"][1]==r["combined"]
            out.append(data)
        print(name,i,[sum(bool(d and d["best"][1]>=k) for d in out) for k in (1,2,3,4)],
              round(process_time()-t,2),flush=True)
    delivery.store(ROOT/f"{name}.json.gz",dict(data=out,cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    for name in sys.argv[1:]:
        run(name)
