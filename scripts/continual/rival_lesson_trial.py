"""CL2033. No training on the current cut. Interleave prediction and memory writes."""
from pathlib import Path
import sys

import numpy as np
from . import rival_lesson as model, rival_lesson_practice as prep
from .rival_lesson_practice import ROOT,match,latent

ROLES=("stock","carry","frozen","opposite","latest","reverse")


def acquire(panel,files):
    if panel not in ("earlier","next","carry"):
        raise ValueError(panel)
    data=[]
    for name in ("earlier","next"):
        if name!=panel:
            path=ROOT/f"fit-{name}.json.gz"
            d=match.env.read(path)
            assert d["pins"]==match.pins(d["pins"])
            files.update([path,*map(Path,d["pins"])])
            data.extend(d["rows"])
    return model.learn(data)


def decision(params,body,patch,history):
    f,ref,z,_=params
    prediction=model.expectation(*body,f,z)
    x=model.key(f)
    out={"stock":np.zeros(11)}
    estimates={}
    for k,store in history.items():
        miss=prediction+store.read(x)
        estimates[k]=miss.tolist()
        out[k]=patch.read(x,miss)
    out["reverse"]=-out["carry"]
    return out,estimates,x,prediction


def observe(history,x,forecast,params,body,case):
    _,p,t,m=case
    f,_,_,_=params
    track=model.Sight(*body,np.sign(f[0]))
    for _,reading,q,_ in p["obs"][t:t+46]:
        track.see(reading,q)
    for mem in history.values():
        mem.update(x,forecast,track.value)
    return dict(near=None if track.value is None else track.value.tolist(),
                departure=None if track.departure is None else track.departure.tolist(),
                distance=track.distance)


def trial(panel):
    if panel not in ("earlier","next"):
        raise ValueError(panel)
    files={Path(__file__),Path(model.__file__),ROOT/"PILOT.md"}
    patch=acquire(panel,files)
    memory={name:model.Memory(name) for name in ROLES[1:-1]}
    records=[]
    with match.native(files) as court:
        for case,body,params in prep.inputs(panel,files):
            cut,p,t,m=case
            f,ref,z,_=params
            offsets,est,x,pred=decision(params,body,patch,memory)
            # Evaluate the first changed stroke, then observe only the original
            # optical encounter to teach each role for the next historical cue.
            keys={}
            for name,d in offsets.items():
                keys.setdefault(d.tobytes(),name)
            players={k:prep.actor(court,body,case,params,offsets[k]) for k in keys.values()}
            values=court.run(cut,players)
            assert prep.check(values["stock"],case)
            observed=observe(memory,x,pred,params,body,case)
            result={k:values[keys[d.tobytes()]] for k,d in offsets.items()}
            records.append(dict(index=prep.index(m),f=f.tolist(),z=z.tolist(),ref=ref.tolist(),
                          estimates=est,observed=observed,actions={k:a.tolist() for k,a in offsets.items()},
                          outcomes=result))
            marks=["".join(str(int(g["win"])) for g in v["grades"]) for v in result.values()]
            if len(set(marks))>1 or not marks[0].startswith("1") or not len(records)%10:
                print(panel,len(records),prep.index(m),*marks,np.round(pred*1000).astype(int),
                      round(match.env.cpu(),2),flush=True)
        match.store(ROOT/f"pilot-{panel}.json.gz",files,rows=records,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7700)
    trial(sys.argv[1])
