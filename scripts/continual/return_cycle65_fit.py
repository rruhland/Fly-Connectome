"""Learn a recurrent direct motor from stationary launches and their resulting flights."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import return_cycle65_bank as bank
from .return_cycle65_bank import ROOT,W,es

GROUPS=10
OFFERS=3
N=28
STEPS=480
BASE=2065010
SEED=2065610


def difficulty(epoch):
    return float(np.clip((epoch-50)/305,0.,1.))


def metric(r):
    count=r[...,1]
    return np.stack((r[...,0].mean((1,2)),count.mean((1,2)),(count>=1).sum((1,2)),
                     (count>=2).sum((1,2)),(count>=3).sum((1,2)),count.max((1,2)),
                     r[...,5].mean((1,2))),axis=1)


def fitness(r):
    # All offspring share drops. Give slightly greater weight to post-first evidence.
    paid=r[...,0]
    return (.22*paid[:,:,0]+.78*paid[:,:,1:].mean(axis=2)).mean(axis=1)


def verify():
    start=process_time()
    data=bank.generate(2065000,8,4)
    weights=np.random.default_rng(2065001).normal(0.,1.1,(4,W))
    scores,tapes,saved=bank.run(data,weights,trace=True)
    np.testing.assert_array_equal(scores,bank.run(data,weights))
    assert (np.abs(tapes[...,12:15])<=34).all() and (np.abs(tapes[...,15:18])<=8).all()
    for i,w in enumerate(weights):
        np.testing.assert_array_equal(scores[i],bank.run(data,w)[0])
    ticks,groups=0,0
    from .pitch_field import common_heights,streak
    for group in range(8):
        world=bank.prior.delivery.sim.Court(data.params[group],data.kernels[group])
        tape=tapes[0,group]
        actions=np.zeros((4,bank.STEPS,5))
        actions[:,:,1:4]=tape[:,:,12:15]+tape[:,:,20:23]
        full=world.advance(actions,dense=True)
        np.testing.assert_array_equal(np.round(full[:,:-1,-1,2:5]),tape[:,1:,6:9])
        for s,d in zip(scores[0,group],full,strict=True):
            end=int(s[14])
            a=d[:end]
            hits=bank.field.contacts(a)
            h=common_heights(a,bank.field)
            for x,j in ((.045,1),(.025,2),(.050,3)):
                assert streak(hits,h,x)==s[j]
            groups+=1
            ticks+=end
    print("checked",groups,ticks,"CPU",process_time()-start,flush=True)


def fit(mode):
    if mode not in ("carry","frozen"):
        raise ValueError(mode)
    t=process_time()
    pop=es.Population(np.zeros(W),np.random.default_rng(SEED),sigma=.64,size=N)
    history=[]
    means=[]
    where=ROOT/(mode+".npz")
    if where.exists():
        raise FileExistsError(where)
    for j in range(STEPS):
        batch=bank.generate(BASE+j,GROUPS,OFFERS,difficulty(j))
        w=np.vstack([pop.mean,pop.proposals()])
        grade=bank.run(batch,w,mode)
        performance=fitness(grade)
        pop.update(performance[1:])
        means.append(w[0].copy())
        history.append(np.r_[pop.scale,metric(grade)[0],np.max(performance[1:])])
        if (j+1)%20==0:
            print(j+1,round(difficulty(j),2),np.mean(history[-20:],0).round(3),round(process_time()-t,3),flush=True)
    with where.open("xb") as out:
        np.savez_compressed(out,course=np.array(means),stats=np.stack(history),params=pop.mean,
                            cpu=process_time()-t)


if __name__=="__main__":
    if sys.argv[1]=="verify":
        verify()
    else:
        fit(sys.argv[1])
