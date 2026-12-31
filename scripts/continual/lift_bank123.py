"""Train an ensemble of direct feedback skills for repeated lift, offline."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import rebound_practice107_screen as source
from .rebound_practice107_bank import prior,base,delivery,rig,bank,MODES,W

ROOT=Path("artifacts/cl2123_lift_bank")
PLAN=ROOT/"PROTOCOL.md"
KINDS=("blend","base","curve","lively","swing")
EPOCHS=320
SEED=2123100
SIZE=20
M=4


def pins():
    return source.train.sources()|{PLAN,Path(__file__),Path(source.__file__),
           source.train.FIT,source.train.CHECK}


def draw(seed,n=8,offers=M,kind="blend",test=False,stress=False):
    """Sample physics *for the simulator only*. All heights in meters."""
    rng=np.random.default_rng([seed,123])
    if kind not in KINDS or n<1 or offers<1:
        raise ValueError("unexpected practice field")
    which=(np.arange(n)+seed)%4 if kind=="blend" else np.full(n,KINDS.index(kind)-1)
    d=base.create(seed,n,offers,1.,test)
    g=bank.prior.sample.fitted
    rand=rng.uniform
    width=1.75 if stress else 1.
    designs=np.zeros((n,9))
    designs[:,0]=rand(28.,59.,n)
    designs[:,1]=1.
    designs[:,2]=rand(-1.7,1.7,n)*width
    designs[:,3]=rand(-13.,13.,n)
    designs[:,4]=rng.integers(4,size=n)
    designs[:,5]=rand(.14,.27,n)
    designs[:,6]=rand(.598,.681,n)
    designs[which==2,6]=rand(.70,.82,int(sum(which==2)))
    designs[which==1,7:]=rand([.235,.002],[.425,.026],(int(sum(which==1)),2))
    designs[which==3,6]=rand(.614,.736,int(sum(which==3)))
    # Coupled response identities are separated by the underlying field.
    # Use fixed proportions of rigid and rotating tools, independent of the arm.
    for i,a in enumerate(d.config):
        a[2]=(rng.choice((3,4)) if which[i]==3 else rng.choice((0,2,2,2)))
    shared=rand(-.004,.004,(n,1))
    group=rand(.347,.429,(n,1))
    if stress:
        group+=rand(-.073,.045,(n,1))
    reps=np.repeat(designs,offers,axis=0)
    reps[:,3]+=rand(-2.5,2.5,n*offers)
    pos=rand(-1.,1.,(n,offers,3))*[.009*width,.012*width,.022]
    pos[:,:,1]+=shared
    pos[:,:,2]+=group
    vel=rand(-1.,1.,pos.shape)*[.023*width,.054*width,0.]
    d.p[:]=g.parameters(reps,pos.reshape(-1,3),vel.reshape(-1,3)).reshape(n,offers,192)
    return d


def value(a):
    wins=a[...,1]
    # Reserve most of the marginal weight for keeping the next one.
    x=(.70*(wins>=1)+3.*(wins>=2)+5.*(wins>=3)+
       2.2*np.maximum(0.,wins-3.)+.15*np.minimum(4.,a[...,2])+.16*a[...,3])
    next_up=np.zeros_like(x)
    alive=np.ones_like(x)
    for j in (7,9,11):
        up=np.clip((a[...,j]+.035)/.235,0.,1.)
        lift=np.clip((a[...,j+1]-.010)/.043,0.,1.)
        next_up+=alive*(.14*up+.8*lift*up+.35*lift)
        alive*=.10+.90*lift*up
    return x+next_up+.15*a[...,0]-.65*a[...,5]


def fit(kind):
    start=process_time()
    path=ROOT/f"{kind}.npz"
    if path.exists():
        raise FileExistsError(path)
    original=source.load()[0]
    rng=np.random.default_rng([SEED,KINDS.index(kind)])
    es=bank.es.Population(original.copy(),rng,1.10,SIZE)
    history=[]
    for i in range(EPOCHS):
        batch=draw(SEED+i,kind=kind)
        w=np.vstack([es.proposals(),es.mean,original])
        result=source.fast.run(batch,w,"frozen")
        improvement=value(result)-value(result[-1])
        wins=result[...,1]
        lost=((wins==0)&(wins[-1]>0))
        rank=np.mean(improvement-1.45*lost,axis=(1,2))
        history.append([rank[-2],max(rank[:-2]),es.scale,
              *(int((r>=k).sum()) for k in (1,2,3,4) for r in wins[-2:])])
        es.update(rank[:-2])
        if not (i+1)%40:
            print(kind,i+1,np.round(np.sum(history[-40:],axis=0),1),
                  round(process_time()-start,2),flush=True)
    with path.open("xb") as f:
        np.savez_compressed(f,pins=json.dumps(delivery.pins(pins())),history=history,
                   weights=es.mean,cpu=process_time()-start)


def load(files):
    files.update(pins())
    weights=[source.load()[0]]
    cpu=0.
    digests=delivery.pins(pins())
    for k in KINDS:
        path=ROOT/f"{k}.npz"
        with np.load(path,allow_pickle=False) as a:
            assert digests==json.loads(str(a["pins"]))
            assert a["history"].shape==(EPOCHS,11)
            cpu+=float(a["cpu"])
            weights.append(a["weights"])
        files.add(path)
    return np.stack(weights),cpu


if __name__=="__main__":
    for name in sys.argv[1:]:
        fit(name)
