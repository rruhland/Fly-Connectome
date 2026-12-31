"""CL2026. Direct inspection of repeated turns independently of the practice objective."""
from time import process_time
from pathlib import Path
import numpy as np

from . import pitch_echo_fit as fit
from .pitch_echo_fit import ROOT,work,live,policy

OUT=ROOT/"probe.npz"


def models():
    memory,static=[np.load(ROOT/f"{k}.npz")["params"] for k in ("memory","static")]
    return dict(stock=(policy.prior(),False),memory=(memory,True),erase=(memory,False),
                static=(static,False))


def evaluate(p,recursive,data):
    values=[]
    for start in range(0,len(data.label),112):
        subset=data.take(slice(start,start+112))
        y,u,on=fit.simulate(subset,p,recursive,trace=True)
        grade=fit.grade(y,u,on)
        motion=[live.s.audit.motion(np.pad(v,((0,0),(1,0),(0,0))))
                    for v in (u,y[:,:,-1,fit.c.Q])]
        n=len(y)
        valid=np.maximum(0,np.max(np.arange(y.shape[1])*on,axis=1))
        power=[]
        for v,t in zip(y,valid,strict=True):
            z=fit.c.contacts(v[:t+1])
            power.append([live.s.audit.sequence(z),live.s.audit.sequence(z,.050)])
        values.append(np.column_stack([grade,*motion,power]))
    return np.vstack(values)


def main():
    start=process_time()
    data=work.pool("practice",202653,48)
    # Draw once, independent of method and centered around every practice group.
    rng=np.random.default_rng(202654)
    data=data.take(np.concatenate([rng.choice(np.flatnonzero(data.label==i),96,replace=False)
                                   for i in np.unique(data.label)]))
    output={}
    for k,(p,r) in models().items():
        v=output[k]=evaluate(p,r,data)
        power=v[:,-2]
        print(k,len(v),int(power.sum()),int((power>=1).sum()),int((power>=2).sum()),
              int((power>=3).sum()),int((v[:,-1]>=2).sum()),np.round(v.mean(0),3),
              round(process_time()-start,2),flush=True)
    with OUT.open("xb") as f:
        np.savez_compressed(f,**output,group=data.label,cpu=process_time()-start)


if __name__=="__main__":
    main()
