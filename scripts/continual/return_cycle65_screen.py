"""Practice transfer, equal exposure, a chronological reissue and a held-out sensor shift."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import return_cycle65 as control, return_cycle65_fit as train
from .return_cycle65_fit import bank, ROOT
from .return_cycle65_bank import prior

FIT={k:ROOT/(k+".npz") for k in ("carry","frozen")}
MODES=("carry","reset","frozen","erase","independent")


def role(name):
    return ("frozen","frozen") if name=="independent" else ("carry",name)


def read():
    return {k:np.load(p)["params"] for k,p in FIT.items()}


def replay(w,mode,trace,last):
    n=0
    for sets,weights in zip(trace,last,strict=True):
        skill=control.Skill(w,mode)
        for attempt,target in zip(sets,weights,strict=True):
            drive=skill.start()
            for a in attempt:
                if a[0]==0.:
                    continue
                ref,rate,q,dq=(a[j:j+3].tolist() for j in (12,15,6,9))
                step=drive.read(ref,rate,q,dq,*a[2:6],bool(a[1]))
                if step!=a[20:23].tolist():
                    raise AssertionError((n,step,a[20:23]))
                n+=1
            np.testing.assert_allclose(skill.save()[1:],target,atol=1.e-10,rtol=0.)
    return n


def stats(x):
    def summarize(r):
        return dict(mean=float(r.mean()),maximum=int(r.max()),counts=[int((r>=n).sum()) for n in (1,2,3,4,8)])
    return {label:summarize(x[...,k]) for k,label in [(1,"main"),(2,"lower"),(3,"higher")]}


def main():
    t=process_time()
    fit=read()
    summary={}
    records={}
    for label,difficulty in (("first",0.),("varied",1.)):
        draw=bank.generate(2065801 if label=="first" else 2065802,80,6,difficulty,True)
        group={}
        for name in MODES:
            key,k=role(name)
            grade,trace,last=bank.run(draw,fit[key],k,trace=True)
            n=replay(fit[key],k,trace[0],last[0])
            records[label+"_"+name]=grade
            group[name]=dict(checked=n,**stats(grade))
            print(label,name,n,group[name]["main"],flush=True)
        summary[label]=group
    cost={k:float(np.load(p)["cpu"]) for k,p in FIT.items()}
    np.savez_compressed(ROOT/"held.npz",**records)
    paths=bank.sources()|{*FIT.values(),Path(__file__),Path(train.__file__),Path(control.__file__),
                          ROOT/"held.npz"}
    data=dict(panels=summary,practice=cost,cpu=process_time()-t+sum(cost.values()),
              pins=prior.delivery.pins(paths))
    with (ROOT/"screen.json").open("x") as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
