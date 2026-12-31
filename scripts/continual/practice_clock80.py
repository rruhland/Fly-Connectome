"""Retrospective measurement of timing in the CL2065/69 approximate camera."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import whole_drive69_screen as later
from .whole_drive69_screen import train,screen,bank
from .return_cycle65_screen import train as early,prior

ROOT=Path("artifacts/cl2080_practice_clock")
PLAN=ROOT/"PROTOCOL.md"
OUT=ROOT/"summary.json"
COST=.00481


def geometry(draw):
    middle=draw.evidence[...,0]
    stamp=draw.evidence[...,1]
    read=np.arange(bank.STEPS)/30.
    valid=(middle>0)&(middle+8<=np.arange(bank.STEPS)*20)
    future=(stamp>read)&valid
    misses=(stamp+COST>read)&valid
    return valid,future,misses


def corrected(draw):
    camera=draw.evidence.copy()
    camera[...,0][camera[...,1]+COST>np.arange(bank.STEPS)/30.]=0.
    fixed=replace(draw,evidence=camera)
    assert not geometry(fixed)[2].any()
    return fixed


def clocks(draw):
    valid,future,late=geometry(draw)
    last=8.-draw.evidence[...,0][valid]
    if len(last):
        assert last.max()<0.
    return dict(offers=int(np.prod(valid.shape[:-1])),candidates=int(valid.sum()),
                host=int(future.sum()),late=int(late.sum()),
                last_sample_max_s=float(last.max()/600.) if len(last) else None,
                offers_host=int(future.any(axis=-1).sum()),offers_late=int(late.any(axis=-1).sum()))


def practice(model):
    counts=Counter()
    maximum=-np.inf
    for j in range(model.STEPS):
        d=bank.generate(model.BASE+j,model.GROUPS,model.OFFERS,model.difficulty(j)) if model is early else train.draw(206920+j)
        row=clocks(d)
        maximum=max(maximum,row.pop("last_sample_max_s"))
        counts.update(row)
    return dict(counts,last_sample_max_s=maximum)


def contrast(draw,fixed,w,mode,expected):
    a,x,_=bank.run(draw,w,mode,True)
    b,y,_=bank.run(fixed,w,mode,True)
    np.testing.assert_array_equal(a[0],expected)
    available=geometry(draw)[2]
    used=(x[0,...,1]!=0)&available
    active=(x[0,...,0]!=0)
    diff=(x[0,...,20:23]!=y[0,...,20:23]).any(axis=(-1,-2))
    # Within an offer, changed feedback can follow memory from an earlier offer.
    assert not (diff&~np.logical_or.accumulate(available.any(axis=-1),axis=-1)).any()
    original=screen.stats(a)["main"]
    updated=screen.stats(b)["main"]
    starts=lambda g:int((g[...,13]<bank.STEPS).sum())
    return dict(original=original,corrected=updated,starts=[starts(a),starts(b)],
                retimed=int((a[...,13]!=b[...,13]).sum()),changed=int(diff.sum()),
                receipts=int(used.sum()),receipts_active=int((used&active).sum()),
                changed_grade=int((a[...,1]!=b[...,1]).sum()),
                shifts=later.compare(b[0],a[0]))


def assessment(label,files):
    if label=="shift":
        draw=bank.generate(later.SEED,later.N,later.T,1.,True)
        models={k+"-"+m:(v,m) for k,v in later.read().items() for m in ("carry","frozen","reset")}
        path=later.ROOT/"results.npz"
        prefix=""
    else:
        assert label in ("first","varied")
        draw=bank.generate(2065801 if label=="first" else 2065802,80,6,float(label!="first"),True)
        params=screen.read()
        models={k:(params[screen.role(k)[0]],screen.role(k)[1]) for k in screen.MODES}
        path=early.ROOT/"held.npz"
        prefix=label+"_"
    files.add(path)
    fixed=corrected(draw)
    report={}
    with np.load(path) as earlier:
        for k,(w,mode) in models.items():
            d=contrast(draw,fixed,w,mode,earlier[prefix+k].reshape(*draw.params.shape[:2],bank.OUT))
            report[k]=d
            print(label,k,d["original"]["counts"],d["corrected"]["counts"],d["changed"],flush=True)
    return dict(timing=clocks(draw),models=report)


def run():
    t=process_time()
    files=bank.sources()|{Path(__file__),PLAN,*later.MODELS.values(),*screen.FIT.values(),
                          *(Path(m.__file__) for m in (screen,early,train,later))}
    r={k:practice(m) for k,m in (("CL2065",early),("CL2069",train))}
    print(r,flush=True)
    panels={k:assessment(k,files) for k in ("first","varied","shift")}
    with OUT.open("x") as f:
        json.dump(dict(practice=r,panels=panels,pins=prior.delivery.pins(files),
                       cpu=process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
