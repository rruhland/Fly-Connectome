"""Closed-loop practice returns to a direct joint readout. No online search."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import ready_stance73_acquire as practice, ready_stance73_memory as memory
from .ready_stance73_acquire import LOG,ROOT,delivery

OUT=ROOT/"fit.json"
PLAN=ROOT/"TRANSFER.md"


def examples():
    d=json.loads(LOG.read_bytes())
    assert d["aligned"]==288 and delivery.pins(map(Path,d["pins"]))==d["pins"]
    grades=np.array([[[r[1] for r in a] for a in room] for room in d["data"]])
    velocity=np.array([[[r[0] or [np.nan,np.nan] for r in a] for a in room] for room in d["data"]])
    return grades,velocity,np.asarray(d["levels"])


def response(velocity,levels):
    # Within-setting regression removes the constant deflection. Do not let
    # uneven missed measurements change its intercept.
    x=np.stack([velocity[...,0],np.broadcast_to(levels[None,:,None],velocity.shape[:3]),
                velocity[...,1]],axis=-1)
    x[~np.isfinite(x[...,0])]=np.nan
    x-=np.nanmean(x,axis=(1,2),keepdims=True)
    rows=np.nan_to_num(x.reshape(-1,3))
    return np.linalg.lstsq(rows[:,:2],rows[:,2],rcond=None)[0]


def targets(grades,levels):
    z,meet,jerk,coast=grades.transpose(3,0,1,2)
    reward=(z+.4*(z>=2)+.5*(z>=3)+.35*meet-.10*jerk/400.-.05*coast/12.)
    q=reward.mean(axis=2)
    w=np.exp((q-q.max(1,keepdims=True))/.18)
    w/=w.sum(axis=1,keepdims=True)
    return q,w@levels


def fit(g,v,levels):
    b=response(v,levels)
    q,y=targets(g,levels)
    x=[]
    t=[]
    for i,room in enumerate(v):
        for k,turns in zip(levels,room,strict=True):
            m=memory.Memory(dict(response=b,readout=[k,0.,0.]))
            for motion in turns[:-1]:
                m.receive(motion,m.propose())
                x.append(memory.state(m.before,m.bias,m.n))
                t.append(y[i])
    x=np.asarray(x)
    w=np.linalg.solve(x.T@x+np.diag([0.,35.,120.]),x.T@t)
    return dict(response=b.tolist(),readout=w.tolist(),targets=y.tolist(),utilities=q.tolist())


def run():
    start=process_time()
    g,v,levels=examples()
    d=fit(g,v,levels)
    files={PLAN,LOG,Path(practice.__file__),Path(memory.__file__),Path(__file__)}
    d.update(cpu=process_time()-start,pins=delivery.pins(files))
    print(d["response"],d["readout"],flush=True)
    with OUT.open("x") as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
