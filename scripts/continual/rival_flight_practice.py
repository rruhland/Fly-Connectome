"""CL2007. Intervention study. Native state and labels stay in practice."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import json
import sys
from unittest.mock import patch

import numpy as np

from . import rival_flight as learner, rival_pressure_games as live
from .rival_pressure_games import match,job,policy,aim,prior,newer,proof
from . import rival_lattice_train as lattice

ROOT=Path("artifacts/cl2007_rival_flight")
PLAN=ROOT/"PROTOCOL.md"
TRAIN=ROOT/"practice.npz"


def variations(rng):
    eye=np.eye(10)
    r=rng.uniform(-1.7,1.7,(14,10))
    return np.vstack([np.zeros((1,10)),1.25*eye,-1.25*eye,r,-r])


def context(files):
    files.update(Path(m.__file__) for m in (learner,live,match,job,policy,aim,prior,newer,proof,
              match.history,match.choose,lattice,live.live,live.live.base,live.live.base.settle))
    files.update([Path(__file__),PLAN,live.PRACTICE])
    with np.load(live.PRACTICE) as z:
        direction=aim.train(z)
    library=match.history.models(files,job.library(files))
    home=job.read(match.history.ROOT/"settle-0.json.gz")["ready"]
    files.add(match.history.ROOT/"settle-0.json.gz")
    return np.array(home)[:5],library,direction


def samples(case,court,models,pressure):
    (_,_,cut),p,t,m,_=case
    b=m["trial"]
    if not b or b.get("branch")!="wide":
        return
    home,library,direction=models
    start=m["start"]
    arm=match.get_turn(library,home,p["obs"][start][3],p["actions"][start-1][:5],
                       court.limits,b["guess"])
    assert not arm.idle
    for j in range(start,t):
        r,x,*_=p["obs"][j]
        u=arm.prepare(r,x)
        np.testing.assert_allclose(u,p["actions"][j][:5],atol=1.e-9,rtol=0.)
    f=np.array(m["r"]["choice"]["f"])
    assert arm.cue(f)=="wide"
    if pressure and arm.trigger is None:
        z=live.live.origin(library.wide,f,arm.ref,library.normal,arm.original,arm.bridge)
        arm.drive=direction.commands(f,z,arm.ref,court.limits,"learned")
    tape=np.zeros((learner.LENGTH,5))
    n=match.check_start(p,m,t)
    for k in range(min(n,learner.LENGTH-learner.SPAN+1)):
        _,x,q,ref=p["obs"][t+k]
        tape[k]=arm.command(x,None,np.asarray(q),np.asarray(ref))
        i=k-(arm.revised or 0)
        tape[k:]=arm.drive[i:i+learner.LENGTH-k]
        if (arm.trigger is None or arm.revised is not None or arm.trigger+2<=k):
            view=learner.observe(k,x,q,p["obs"][t+k-1][2],ref,tape,int(np.sign(f[0])))
            if view is not None:
                np.testing.assert_allclose(tape[:n],np.array(p["actions"][t:t+n])[:,:5],
                                            atol=1.e-8,rtol=0.)
                ix=m["i"],m["p"],m["j"]
                event=p["placements"]["delivered"][ix[-1]]
                yield ix,cut,tape,view,event
                return
    raise ValueError((m["i"],m["p"],m["j"],"no public update"))


def native(court,cut,tapes,dx=0.,height=0.):
    a=court.native
    engine=court.job.fork.engine.native.advance
    c=court.body.restore(cut,a,court.hand,court.long)
    c=lattice.shifted(a,c,dx)
    if height:
        c=court.t.A.shifted(a,c,height)
    with patch.object(engine,"LEAD",14):
        return engine.extended(a,court.env[1],c,bool(cut["latch"]),tapes)[0]


def practice(pilot=False):
    start=process_time()
    files=set()
    models=context(files)
    rng=np.random.default_rng(200707)
    data=[]
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for case in match.history.cases(files):
            for key,cut,tape,view,event in samples(case,court,models,False):
                for j,shift in enumerate([0.,-.023,.023,-.046,.046]):
                    obs=view.x.copy()
                    obs[0]+=shift
                    z=variations(rng)
                    u=learner.drive(tape,view.k,view.side,z)
                    out=native(court,cut,u,shift)
                    if not j:
                        stopped=key==(23,0,3)
                        assert bool(out["legal"][0])==(event["near_landed"] and not stopped),key
                        assert bool(out["approach"][0,18])==(bool(event["near_contact"]) and not stopped),key
                    data.append(dict(key=(*key,j),**vars(replace(view,x=obs)),z=z,f=case[3]["r"]["choice"]["f"],
                                    jerk=np.sqrt(np.mean(np.diff(u,n=2,axis=1)**2,axis=(1,2))),
                                    **{k:out[k] for k in ("legal","landing","exit","approach")}))
                print(key,len(data),view.k,sum(x["legal"][0] for x in data[::5]),
                      round(process_time()-start,2),flush=True)
                if pilot and len(data)>=10:
                    print(court.limits,data[0]["exit"][0])
                    return
    with TRAIN.open("xb") as h:
        np.savez_compressed(h,**{k:np.array([row[k] for row in data]) for k in data[0]})
    with (ROOT/"practice.json").open("x") as h:
        json.dump(dict(cpu=process_time()-start,pins=job.pins(files|{TRAIN})),h,allow_nan=False,indent=2)
        h.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    practice(sys.argv[1:]==["pilot"])
