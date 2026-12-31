"""A single challenge comparing memory, wrong histories and static movements."""
from pathlib import Path
from time import process_time
import json

import numpy as np
from . import lift_bank123_lessons as lessons
from .lift_bank123_lessons import train,ROOT,delivery,screen,crossed,source,memory,NAMES

SEED=2123900
COUNT=32
ROLES=("carry","reset","wrong",*NAMES)
SCORES=ROOT/"test.npz"
OUT=ROOT/"test.json"


def exchange(d):
    # Negative control only. Give each player a past which belongs to a
    # different material and the other body class, never a future history.
    n=len(d.config)
    idx=np.arange(n)
    for i in range(n):
        local=np.arange(i//8*8,i//8*8+8)
        j=local[((local-i)%4==1)&(d.config[local,0]!=d.config[i,0])]
        assert len(j)==1
        idx[i]=int(j[0])
    assert sorted(idx)==list(range(n))
    return idx


def roles(forest,data,wrong):
    x,cues,lesson,rough=data
    k,n,l,f=x.shape
    assert k==len(NAMES) and n==len(cues)
    choices=np.zeros((3,n,l),int)
    for r in range(3):
        instances=[memory.Memory() for _ in range(n)]
        for j in range(l):
            for i,room in enumerate(cues):
                if room[j] is None:
                    continue
                read=instances[wrong[i] if r==2 else i]
                choices[r,i,j]=memory.choose(forest,read.info(room[j]))
            if r==1:
                continue
            for i,a in enumerate(instances):
                a.add(lesson[choices[r,i,j]][i][j])
    i,j=np.indices((n,l))
    np.testing.assert_array_equal(choices[0,:,0],choices[1,:,0])
    np.testing.assert_array_equal(choices[0,:,0],choices[2,:,0])
    def all_rows(a):
        return np.concatenate((a[choices,i,j],a),axis=0)
    return all_rows(x),all_rows(rough),choices


def stats(scores,rough,choices):
    report={}
    for role,v,u in zip(ROLES,scores,rough,strict=True):
        def motion(a):
            cost,energy,travel=a.sum(axis=(0,1))
            return dict(jerk=900.*float(np.sqrt(cost/max(1.,energy))),travel=float(travel))
        report[role]=dict(**source.stats(v),motion=motion(u),
                         first=source.stats(v[:,:1]),later=source.stats(v[:,1:]))
    for role,c in zip(ROLES[:3],choices,strict=True):
        report[role]["choices"]=np.bincount(c[scores[0,...,13]<50],
                              minlength=len(NAMES)).tolist()
    diff={role:[source.compare(scores[0],z,h) for h in (1,2,3,4)] for role,z in zip(
                            ROLES[1:],scores[1:],strict=True)}
    return dict(by_role=report,diff=diff,n=int(np.prod(scores.shape[1:3])),
           starts=int(np.sum(scores[0,...,13]<50)),
           oracle=screen.compare(scores[3:])["oracle"],
           changed={k:int(np.sum(c!=choices[0])) for k,c in zip(ROLES[1:3],choices[1:],strict=True)})


def criteria(summary):
    def beats(k):
        rows=summary["diff"][k]
        return rows[1]["omit"]>0 and rows[2]["omit"]>0
    d=summary["diff"]
    return dict(previous=d["old"][0]["net"]>=0 and beats("old"),
               best=all(beats(k) for k in NAMES),reset=beats("reset"),wrong=beats("wrong"))


def run():
    t=process_time()
    files={Path(__file__)}
    forest,fit=lessons.load(files)
    w,_=train.load(files)
    tests=[]
    mask=[]
    for i in range(COUNT):
        d=crossed(SEED+i)
        tests.append(roles(forest,lessons.samples(d,w),exchange(d)))
        mask.append(screen.masks(SEED+i,screen.ROOMS,d.config))
    x,z,choices=[np.concatenate(a,axis=1) for a in zip(*tests)]
    results={}
    for name in mask[0]:
        keep=np.concatenate([v[name] for v in mask])
        data=stats(x[:,keep],z[:,keep],choices[:,keep])
        results[name]=data
        print(name,[q["count"] for q in data["by_role"].values()],data["oracle"]["per_offer"],
              criteria(data),flush=True)
    with SCORES.open("xb") as f:
        np.savez_compressed(f,x=x,z=z,choices=choices)
    with OUT.open("x") as f:
        json.dump(dict(results=results,checks=criteria(results["all"]),roles=ROLES,
               fit=fit,cpu=process_time()-t,pins=delivery.pins(files|{SCORES})),
                f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
