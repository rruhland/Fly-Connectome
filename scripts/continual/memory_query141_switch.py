"""Unannounced shifts. Each history chooses before receiving the next lesson."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import memory_query141_screen as lab
from .memory_query141_screen import ROOT,train,motor,study,source,delivery,PROFILES

SEED=2141500
CASES=("stable","material","tilt","arm","drop","all")
ROLES=("carry","uniform","last","first","reset","boundary")
BATCH=8
N=16
T=4


def generate(seed):
    """Separate changes to contact material, angle, body or optical arrival."""
    a=study.draw(seed,N,T*3,True)
    b=study.draw(seed+101,N,T,True)
    def section(index):
        ix=slice(T*index,T*(index+1))
        return type(a)(a.p[:,ix].copy(),a.k.copy(),a.config.copy(),a.lens[:,ix].copy())
    prior,after=section(0),section(2)
    def change(key):
        d=section(1)
        if key in ("material","all"):
            d.p[:,:,109]=b.p[:,:,109]
            d.p[:,:,141:144]=b.p[:,:,141:144]
        if key in ("tilt","all"):
            d.p[:]=study.slope.slope(d.p,-d.p[...,108])
        if key in ("arm","all"):
            d.config[:]=b.config
            d.k[:]=b.k
            # Ensure the grip changes even in the common desk-pitch group.
            same=d.config[:,2]==a.config[:,2]
            d.config[same,2]=(d.config[same,2]+2)%5
            assert (d.config[:,2]!=a.config[:,2]).all()
        if key in ("drop","all"):
            d.p[:,:,115:121]=b.p[:,:,115:121]
            d.p[:,:,138]=b.p[:,:,138]
            d.lens[:]=b.lens
        return d
    return prior,[change(k) for k in CASES],after


def field(d,w,profile):
    x,tapes,states=source.run(d,w,profile,True)
    assert not states.any()
    # Store causal public responses of each candidate for this offline
    # intervention. Nothing from a non-selected path enters a memory.
    cues=[]
    for i in range(N):
        row=[]
        for j in range(T):
            visible=train.cue(tapes[0,i,j])
            items=[]
            for k in range(len(w)):
                assert visible==train.cue(tapes[k,i,j])
                items.append(train.observe(tapes[k,i,j],k,visible))
            row.append((visible,items))
        cues.append(row)
    return x,cues


def study_roles(fields,models):
    scores=np.empty((len(ROLES),N,3,T,24),float)
    moves=np.zeros(scores.shape[:-1],np.int8)
    for a,role in enumerate(ROLES):
        for i in range(N):
            m=motor.Memory("carry" if role=="boundary" else role)
            for phase,(x,cues) in enumerate(fields):
                if role=="boundary":
                    m=motor.Memory()
                for j,(cue,items) in enumerate(cues[i]):
                    k=0 if cue is None else m.choose(cue,models)
                    scores[a,i,phase,j]=x[k,i,j]
                    moves[a,i,phase,j]=k
                    m.add(items[k])
    np.testing.assert_array_equal(moves[0,:,0],moves[-1,:,0])
    return scores,moves


def run(seed,w,profile,models):
    prior,alternatives,after=generate(seed)
    a,b=field(prior,w,profile),field(after,w,profile)
    result=[]
    call=motor.forest
    cache={}
    def remember(trees,x):
        if x not in cache:
            cache[x]=call(trees,x)
        return cache[x]
    with patch.object(motor,"forest",remember):
        for mid in alternatives:
            result.append(study_roles((a,field(mid,w,profile),b),models))
    values,motion=map(np.stack,zip(*result,strict=True))
    assert np.all(values[:,:,:,0]==values[0:1,:,:,0])
    assert np.all(values[:,-1,:,2]==values[0:1,-1,:,2])
    assert np.all(motion[:,:,:,0,0]==motion[0:1,:1,:,0,0])
    assert np.all(motion[:,-2,:,2]==motion[0:1,-2,:,2])
    return values,motion


def summarize(tape):
    def block(x):
        return {k:dict(win=study.summary(v),counts=[study.summary(s[:,None])["count"]
                  for s in v.transpose(1,0,2)],effect=lab.compare(x[0],v))
                     for k,v in zip(ROLES,x,strict=True)}
    fields={k:dict(shift=block(v[:,:,1]),again=block(v[:,:,2])) for k,v in zip(CASES,tape,strict=True)}
    # Sum changes by original installation. The return to A uses the same
    # four offers in each branch, so these are paired interventions.
    totals=tape[1:,:,:,1:].transpose(1,2,0,3,4,5)
    pooled=block(totals.reshape(len(ROLES),totals.shape[1],-1,24))
    return dict(before=block(tape[0,:,:,0]),cases=fields,pooled=pooled)


def main(name):
    files={Path(__file__),Path(lab.__file__)}
    t=process_time()
    w,models,_,_=train.load(name,files)
    trials=[]
    for i in range(BATCH):
        trials.append(run(SEED+i,w,PROFILES[name],models))
        print(name,i+1,round(process_time()-t,1),flush=True)
    data,choices=[np.concatenate(rows,axis=2) for rows in zip(*trials,strict=True)]
    result=summarize(data)
    print(name,[(k,r["win"]["count"]) for k,r in result["pooled"].items()],flush=True)
    path=ROOT/f"switch-{name}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,data=data,choices=choices)
    with (ROOT/f"switch-{name}.json").open("x") as f:
        json.dump(dict(**result,cpu=process_time()-t,pins=delivery.pins(files|{path})),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    for key in sys.argv[1:]:
        main(key)
