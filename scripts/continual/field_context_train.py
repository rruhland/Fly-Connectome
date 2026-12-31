"""CL1963 practice. Fit public-history associations from independent future outcomes."""
from pathlib import Path
from time import process_time
import numpy as np

from . import field_context as context, field_rates_score as audit
from .field_rates_score import train, d, c

ROOT = Path("artifacts/cl1963_field_context")
BANK = ROOT/"practice.npz"
SEED = 196301
ORDER = ("quick","lively","soft","broad","desk")


def fixed(rng,group,n,offers,ticks):
    data = d.draw(rng,n*offers,ticks,group)
    p = data.params.reshape(n,offers,-1)
    # Keep camera, arm and restitution, release a new ball with new spin.
    p[:,:,:115] = p[:,:1,:115]
    p[:,:,121:138] = p[:,:1,121:138]
    p[:,:,141:] = p[:,:1,141:]
    for v in (data.delay,data.scale):
        v.reshape(n,offers)[:] = v[::offers,None]
    return data


def practice(data,w,offers):
    _,(dense,u,active,h,v) = train.play(data,w,trace=True)
    q = np.concatenate((np.zeros((len(u),1,3)),np.rint(dense[:,:-1,-1,2:5])),axis=1)
    ref = np.concatenate((np.zeros((len(u),1,3)),u[:,:-1,1:4]),axis=1)
    turns = audit.motion(u)[:,3]
    x,y = [],[]
    for i,lane in enumerate(dense):
        t = np.flatnonzero(active[i])
        observations = context.encode(q[i,t],ref[i,t],h[i,t],v[i,t])
        hits = c.contacts(lane[:t[-1]+1]) if len(t) else np.empty((0,7))
        n = audit.sequence(hits)
        score = (n>0)+.72*(n>=2)+.48*(n>=3)+.24*max(0,n-3)
        score += .25*(audit.sequence(hits,.050)>0)-.006*turns[i]
        if i%offers==0:
            x.append(None if observations is None else observations.values())
        else:
            y.append(score)
    return x,np.mean(np.reshape(y,(-1,offers-1)),axis=1)


def build(nsets=150,offers=7,ticks=47):
    rng = np.random.default_rng(SEED)
    weights = [np.load(audit.MOTORS[k])["weights"] for k in context.MOTORS]
    cohorts,grades = [],[]
    for group in ORDER:
        data = fixed(rng,group,nsets,offers,ticks)
        scores = [practice(data,w,offers) for w in weights]
        x = list(zip(*[a for a,_ in scores],strict=True))
        keep = [i for i,r in enumerate(x) if all(v is not None for v in r)]
        cohorts.append(np.array([x[i] for i in keep]))
        grades.append(np.column_stack([b for _,b in scores])[keep])
        print(group,len(keep),grades[-1].mean(axis=0),flush=True)
    return np.vstack(cohorts).transpose(1,0,2),np.vstack(grades)


if __name__=="__main__":
    t0 = process_time()
    x,y = build()
    with BANK.open("xb") as stream:
        np.savez_compressed(stream,features=x,utility=y,cpu=process_time()-t0)
