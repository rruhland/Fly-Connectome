"""Acquire entire feedback loops, with matched physical conditions across initializations."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import whole_drive69_bank as source
from .whole_drive69_bank import ROOT,LOGS,fit,bank,screen

STEPS=360
GROUPS=12
OFFERS=3
N=28
ARC=ROOT/"seeds.npz"
ROLES=("demo","zero","previous")


def draw(seed,groups=GROUPS,offers=OFFERS):
    def sample(i,g,d):
        return bank.generate(seed+(i+1)*10000,g,offers,d)
    assert groups%6==0
    segments=[sample(i,groups*n//6,d) for i,(n,d) in enumerate(((1,.30),(1,.75),(4,1.)))]
    return bank.Draw(*(np.concatenate([getattr(s,k) for s in segments]) for k in bank.Draw.__annotations__))


def fitness(grade,tape):
    ref=tape[...,12:15]
    enabled=tape[...,0]
    excursion=np.maximum(0.,(np.abs(ref)-28.)/6.)
    duration=np.maximum(enabled.sum(axis=-1),1.)
    saturation=(enabled*excursion.mean(axis=-1)).sum(axis=-1)/duration
    streak=grade[...,1]
    quality=(grade[...,0]+.9*(streak>=2)+1.50*(streak>=3)
             +.40*(streak>=4)-1.75*saturation)
    return quality.mean(axis=(1,2)),saturation.mean(axis=(1,2))


def seeds():
    t=process_time()
    rng=np.random.default_rng(206904)
    initial=rng.normal(0.,1.,(56,18))
    initial[0]=0.
    with np.load(LOGS) as examples:
        policies=fit.regress(initial,**{k:examples[k] for k in ("x","y","low","high","confidence")})
    w=np.vstack([np.zeros(72),screen.read()["carry"],policies])
    # Use only acquisition trials to select the single demonstration start.
    group=draw(206901,36,4)
    scores=[]
    for part in np.array_split(w,6):
        r,tape,_=bank.run(group,part,trace=True)
        f,sat=fitness(r,tape)
        scores.append(np.column_stack((f,sat,screen.train.metric(r))))
    y=np.concatenate(scores)
    k=int(y[2:,0].argmax())+2
    print(y[[0,1,k]],flush=True)
    with ARC.open("xb") as f:
        np.savez_compressed(f,weights=w,grades=y,selected=np.array([k,0,1]),cpu=process_time()-t)


def train(role):
    t=process_time()
    with np.load(ARC) as z:
        first=z["weights"][z["selected"][ROLES.index(role)]]
    dest=ROOT/(role+".npz")
    if dest.exists():
        raise FileExistsError(dest)
    steps=[]
    logs=[]
    pop=bank.es.Population(first,np.random.default_rng(206911),sigma=.33,size=N)
    for j in range(STEPS):
        group=draw(206920+j)
        w=np.vstack([pop.mean,pop.proposals()])
        results,tape,_=bank.run(group,w,trace=True)
        score,sat=fitness(results,tape)
        steps.append(w[0])
        logs.append(np.r_[pop.scale,score[0],sat[0],*screen.train.metric(results)[0]])
        pop.update(score[1:])
        if not (j+1)%30:
            print(role,j+1,np.mean(logs[-30:],axis=0).round(3),round(process_time()-t,2),flush=True)
    with dest.open("xb") as f:
        np.savez_compressed(f,means=steps,metrics=logs,params=pop.mean,cpu=process_time()-t)


if __name__=="__main__":
    for k in sys.argv[1:]:
        seeds() if k=="seeds" else train(k)
