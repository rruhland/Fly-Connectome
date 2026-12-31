"""Acquire complementary direct joint movements without defining body classes."""
from pathlib import Path
import sys
import json
from time import process_time
from unittest.mock import patch
import numpy as np
from . import soft_stop131_train as study,soft_stop131_check as verify
from .soft_stop131_train import bank,fast,delivery

ROOT=Path("artifacts/cl2139_shared_practice")
PLAN=ROOT/"PROTOCOL.md"
PROFILES={"regular":fast.OLD,"middle":fast.MIDDLE}
SEED=2139000
PILOT=96
STEPS=400
SIZE=16
N=6


def inputs(files):
    files.update({PLAN,Path(__file__),Path(verify.__file__),Path(study.__file__)})
    trained=study.previous.load(files)[0]
    early=fast.older.load(files)[0]
    assert early.shape==(N,48)
    return np.vstack((trained,early))


def run(d,models,profile,trace=False):
    w=np.atleast_2d(models)
    if w.ndim!=2 or w.shape[1]!=48:
        raise ValueError("bad feedback shape")
    with patch.object(study,"PROFILES",PROFILES):
        return study.run(d,np.pad(w,((0,0),(0,24))),profile,"reset",trace)


def performance(x):
    # Use repeated sensory conditions in the same field. Include unsuccessful
    # attempts and motion after an optical loss in the training signal.
    n=x[...,1]
    active=2.4*np.minimum(n,1.)+3.6*(n>=2)+4.7*(n>=3)+1.9*np.maximum(0.,n-3.)
    other=.22*np.minimum(5.,x[...,2])+.24*x[...,3]+.5*x[...,4]
    motion=(.55*x[...,5]+.00003*x[...,15]+.052*x[...,18]+.010*x[...,20]
            +.003*x[...,21]+.02*x[...,22])
    velocity=np.clip((x[...,[7,9,11]]+.045)/.27,0.,1.)
    heights=np.clip((x[...,[8,10,12]]-.008)/.044,0.,1.)
    approach=np.sum((.25+.54*velocity)*heights,axis=-1)
    return active+other+approach-motion


def advantage(scores,rivals):
    # Shortfall is not rewarded. A soft maximum still distinguishes candidates
    # when every alternative falls short in the new installation.
    own=scores.mean(axis=2)
    across=rivals.mean(axis=2).max(axis=0)
    x=(own-across)
    return (.14*own+.86*np.logaddexp(0.,x*2.)*.5).mean(axis=1)


def evaluation(x):
    r=x[...,1]
    def marks(v):
        return [int(np.sum(v>=i)) for i in (1,2,3,4,8)]+[int(np.sum(v))]
    every=[marks(v) for v in r]
    best=max(every,key=lambda a:(sum(a[1:3]),a[0]))
    # Diagnostic across a full room, no physical labels. Reuses the same
    # attempts it scores. Never an estimate of causal policy performance.
    choice=np.argmax(performance(x).mean(axis=2),axis=0)
    upper=marks(r[choice,np.arange(len(choice))])
    return dict(each=every,best=best,room=upper,unrestricted=marks(r.max(axis=0)),
          counts=np.bincount(choice,minlength=len(x)).tolist())


def decide(x):
    old=evaluation(x[:1+N])
    new=evaluation(np.concatenate([x[:1],x[1+N:]]))
    a,b=new["room"],new["best"]
    return dict(initial=old,practiced=new,extend=(sum(a[1:3])>=1.15*sum(b[1:3]) and a[0]>=.96*b[0]))


def fit(name):
    start=process_time()
    path=ROOT/f"{name}.npz"
    if path.exists():
        raise FileExistsError(path)
    files=set()
    prior=inputs(files)
    profile=PROFILES[name]
    d=study.draw(SEED-1,8,2)
    with patch.object(study,"PROFILES",PROFILES):
        count=verify.verify(d,np.pad(prior[:2],((0,0),(0,24))),profile,"reset")
    x=run(d,prior,profile,True)
    y=fast.run(d,prior,"reset",True,profile)
    for a,b in zip((x[0][...,:15],*x[1:]),y,strict=True):
        np.testing.assert_array_equal(a,b)
    players=[bank.es.Population(w.copy(),np.random.default_rng([SEED,k]),.90,SIZE)
              for k,w in enumerate(prior[1:])]
    history=[]
    def ensemble():
        return np.vstack((prior[0],*[e.mean for e in players]))
    for epoch in range(STEPS):
        for k,es in enumerate(players):
            seed=SEED+N*epoch+k
            batch=study.draw(seed,8,4)
            models=np.vstack((es.proposals(),ensemble()))
            out=run(batch,models,profile)
            reward=performance(out)
            rivals=np.delete(reward[SIZE:],k+1,axis=0)
            frequency=advantage(reward,rivals)
            es.update(frequency[:SIZE])
            history.append([frequency[SIZE+k+1],frequency[:SIZE].max(),es.scale,
               np.sum(reward[SIZE+k+1].mean(axis=-1)>rivals.mean(axis=-1).max(axis=0)),
               *[int(np.sum(v[...,1]>=i)) for i in (1,2,3,4) for v in out[[SIZE+k+1,SIZE]]]])
        if not (epoch+1)%24:
            print(name,epoch+1,np.round(np.mean(history[-N*24:],axis=0),3),round(process_time()-start,2),flush=True)
        if epoch+1==PILOT:
            checkpoint=ensemble()
            compare=np.vstack((prior,checkpoint[1:]))
            pilot=np.concatenate([run(study.draw(SEED+2600+i,16,6,True),compare,profile)
                     for i in range(12)],axis=1)
            flag=decide(pilot)
            print(name,flag,flush=True)
            if not flag["extend"]:
                break
    with path.open("xb") as f:
        np.savez_compressed(f,prior=prior,pilot=pilot,checkpoint=checkpoint,history=history,
                 w=ensemble(),cpu=process_time()-start,pins=json.dumps(delivery.pins(files)),
                 checks=count)


def load(name,files):
    path=ROOT/f"{name}.npz"
    with np.load(path,allow_pickle=False) as f:
        pins=json.loads(str(f["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        files.update({path,*map(Path,pins)})
        np.testing.assert_array_equal(f["prior"],inputs(files))
        decision=decide(f["pilot"])
        assert len(f["history"])==N*(STEPS if decision["extend"] else PILOT)
        return f["w"],decision,float(f["cpu"]),int(f["checks"])


if __name__=="__main__":
    for name in sys.argv[1:]:
        fit(name)
