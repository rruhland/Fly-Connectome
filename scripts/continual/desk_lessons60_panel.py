"""CL2060. Compare live feedback under identical optical and mechanical draws."""
from pathlib import Path
from time import process_time
import sys
import json

import numpy as np

from . import desk_lessons60_learn as acquired, desk_stress49_reissue as audit
from .desk_lessons60_learn import bank, ROOT, sample, delivery, live, control, policy
from .desk_stress49 import dev

ROLES=("ordinary","learned","masked","opposite","frozen","static","first")
FIT=ROOT/"fit.json"


def inputs():
    data=json.loads(FIT.read_bytes())
    assert delivery.pins(map(Path,data["pins"]))==data["pins"]
    return dict(params=np.load(bank.previous.MOTOR)["params"],
                full=policy.load(ROOT/"full.npz"),erase=policy.load(ROOT/"erase.npz"))


def player(k,actor,data):
    basis=None if k in ("ordinary","static") else data["erase" if k=="masked" else "full"]
    mode="erase" if k=="masked" else "opposite" if k=="opposite" else "full"
    return control.agent(actor,data["params"],basis,mode)


def update(k,actor,evidence):
    if k not in ("frozen","static") and (k!="first" or actor.count==0):
        actor.update(evidence)


def prepare(i,scope):
    if scope in bank.SPLIT:
        p,x=bank.families(i,scope)
        camera=lambda j:bank.camera(i,j,scope,x[j])
        return p,camera,bank.kernels()[0]
    if scope not in ("proxy-same","proxy-early","proxy-late","mjpg-same"):
        raise ValueError(scope)
    mode,body=scope.split("-")
    x,offers,ids=sample.conditions()
    position,velocity,_=map(np.array,zip(*(sample.release(a) for a in offers[i])))
    p=sample.fitted.parameters(np.tile(x[i],(len(position),1)),position,velocity)
    return p,lambda j:sample.camera(x[i],i,j,mode),bank.kernels()[sample.CHOICES.index(body)]


def run(scope):
    t=process_time()
    inputs_0=inputs()
    rows=[]
    n=bank.SPLIT[scope][1] if scope in bank.SPLIT else 8
    groups={k:[] for k in ROLES}
    files=bank.sources()|{Path(__file__),FIT,Path(acquired.__file__),Path(policy.__file__),
                          Path(control.__file__),Path(audit.__file__),ROOT/"full.npz",ROOT/"erase.npz"}
    for i in range(n):
        actors={k:live.prior.player("curve") for k in ROLES}
        p,sense,kernel=prepare(i,scope)
        for j,v in enumerate(p):
            cache={}
            for k,a in actors.items():
                learner=player(k,a,inputs_0)
                token=(id(learner.learned),learner.mode,learner.weights.tobytes(),learner.state.tobytes())
                if token not in cache:
                    r,y=sample.play(v,kernel,sense(j),learner)
                    r.update(i=i,j=j,applied=None)
                    cache[token]=len(rows),y
                    rows.append(r)
                index,evidence=cache[token]
                before=a.save()
                update(k,a,evidence)
                groups[k].append(dict(index=index,before=before,after=a.save()))
        print(scope,i,len(rows),{k:sum(rows[h["index"]]["combined"]>=2 for h in history)
                                 for k,history in groups.items()},round(process_time()-t,2),flush=True)
    delivery.store(ROOT/(scope+".json.gz"),dict(rooms=n,rows=rows,groups=groups,
                            cpu=process_time()-t,pins=delivery.pins(files)))


if __name__=="__main__":
    run(sys.argv[1])
