"""Acquire under delayed camera observations, with independent dense replay."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np

from . import power_practice130 as fast
from .power_practice130 import ROOT,HIGH,OLD,MIDDLE,source,base,bank,delivery,rig,draw,run
from .face_lesson96_train import motions,motor,c
from . import field_rates

VERIFY=ROOT/"checks.json"
FIT=ROOT/"acquired.npz"
SEED=2130100
EPOCHS=640
SIZE=20


def material(files):
    files.update({Path(__file__),Path(field_rates.__file__),Path(motor.__file__),
                   Path(bank.es.__file__),Path(motions.__code__.co_filename)})
    return fast.materials(files)


def check(d,w,mode,pair):
    s,u,m=run(d,w,mode,True,pair)
    np.testing.assert_array_equal(s,run(d,w,mode,False,pair))
    count=0
    prior=base.prior()
    with fast.scope(pair):
        for b,weights in enumerate(w):
            for i,room in enumerate(u[b]):
                agent=motor.Skill(weights,mode)
                for j,rows in enumerate(room):
                    source.train.observe(rows)
                    assert not motions(rows,m[b,i,j],agent,prior)
                    act=rows[:,0]>0
                    count+=int(sum(act))
                    step=rows[:,23:]
                    assert np.max(abs(step))<=pair[0]
                    assert np.max(abs((step-rows[:,17:20])[act]),initial=0)<=pair[1]
                    u0=np.zeros((1,fast.STEPS,5))
                    u0[0,:,1:4]=rows[:,14:17]+step
                    assert np.max(abs(u0))<=34
                    actor=rig.Court(d.p[i,j],d.k[i],[0.]*3,**base.config(d,i))
                    tape=actor.advance(u0,dense=True)[0]
                    np.testing.assert_array_equal(np.rint(tape[:-1,-1,2:5]),rows[1:,8:11])
                    result=s[b,i,j]
                    x=tape[:int(result[14])]
                    hits=c.contacts(x)
                    heights=base.play.lift.common_heights(x,c)
                    for slot,minimum in enumerate((.045,.025,.050),1):
                        assert result[slot]==base.play.lift.streak(hits,heights,minimum)
    return count


def verify():
    t=process_time()
    files=set()
    start=material(files)
    d=draw(SEED-1,8,2)
    w=np.vstack([start,start+np.random.default_rng(SEED-1).normal(size=len(start))])
    data={}
    for pair in (HIGH,OLD,MIDDLE):
        for mode in fast.MODES if pair==HIGH else ["carry"]:
            reads=check(d,w,mode,pair)
            data[str((pair,mode))]=reads
            print(pair,mode,reads,flush=True)
    pilot=np.concatenate([np.stack([run(draw(seed),start,profile=p)[0]
                       for p in (OLD,MIDDLE,HIGH)]) for seed in range(SEED-9,SEED-1)],axis=1)
    results=[source.stats(v) for v in pilot]
    print("pilot",[v["count"] for v in results],flush=True)
    with VERIFY.open("x") as f:
        json.dump(dict(data=data,pilot=results,pins=delivery.pins(files),
                 cpu=process_time()-t),f,allow_nan=False,indent=2)
        f.write("\n")


def fitness(x):
    s=x[...,1]
    value=x[...,0]
    r=.8*value+.90*(s>=1)+1.5*(s>=2)+2.3*(s>=3)+1.4*np.maximum(s-3.,0.)+.5*x[...,3]
    prev=s[-1]
    r-=1.7*((prev>0)&(s==0))+.6*((prev>1)&(s<2))
    return r.mean(axis=(1,2))


def fit():
    files=set()
    t=process_time()
    original=material(files)
    verification=json.loads(VERIFY.read_bytes())
    assert verification["pins"]==delivery.pins(files)
    files.add(VERIFY)
    es=bank.es.Population(original,np.random.default_rng(SEED-2),.84,SIZE)
    history=[]
    for i in range(EPOCHS):
        d=draw(SEED+i)
        w=np.vstack([es.proposals(),es.mean,original])
        x=run(d,w)
        rank=fitness(x)
        history.append([rank[-2],rank[-1],max(rank),es.scale,
            *(int((r[...,1]>=k).sum()) for k in (1,2,3,4,8) for r in x[-2:])])
        es.update(rank[:-2])
        if not (i+1)%40:
            print(i+1,np.round(np.sum(history[-40:],axis=0),1),
                   round(process_time()-t,2),flush=True)
    with FIT.open("xb") as f:
        np.savez_compressed(f,w=es.mean,history=history,cpu=process_time()-t,
                        pins=json.dumps(delivery.pins(files)))


def load(files):
    original=material(files)
    files.update({VERIFY,FIT})
    with np.load(FIT,allow_pickle=False) as a:
        pins=json.loads(str(a["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        files.update(map(Path,pins))
        assert a["history"].shape==(EPOCHS,14)
        return a["w"],original,float(a["cpu"])


if __name__=="__main__":
    {"verify":verify,"fit":fit}[sys.argv[1]]()
