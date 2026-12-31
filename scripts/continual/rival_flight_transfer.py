"""CL2007. Common observation prefix with no access to the rest of the flight."""
import sys
import json
from pathlib import Path

import numpy as np
from . import rival_flight_pilot as pilot
from .rival_flight_pilot import job,match,learner,ROOT,trial,fit,process_time
from .rival_flight_practice import proof,live,newer

PLAN=ROOT/"TRANSFER.md"


def control(opt,model,s,f,tape,choice):
    inputs=[np.asarray(getattr(s,k))[None,...] for k in ("x","q","prior","ref","rates","side")]
    kind,gain=choice
    def respond(stale):
        x=fit.observations(opt,*inputs,np.array([f]),np.array([s.k]),stale=stale)[0]
        return model.control(x,kind)*gain
    motion=respond(False)
    z=np.stack([np.zeros_like(motion),motion,-motion,respond(True)])
    return dict(zip(("stock","learned","opposite","stale"),learner.drive(tape,s.k,s.side,z),strict=True))


def examples(role,files):
    if role=="settle":
        with newer.fixed():
            yield from proof.cases(role,files)
    elif role=="next":
        with live.application(role):
            yield from proof.cases(role,files)
    else:
        raise ValueError(role)


def run(role):
    start=process_time()
    files={PLAN,Path(__file__),pilot.STORE,ROOT/"pilot.json"}
    opt,p=pilot.load(files)
    report=json.loads((ROOT/"pilot.json").read_bytes())
    assert job.pins(map(Path,report["pins"]))==report["pins"]
    with np.load(pilot.STORE) as d:
        j=pilot.selected(d["legal"],d["exit"],d["jerk"])
        assert j==report["choice"]==4
    choice=fit.OPTIONS[j]
    model=fit.fit(fit.features(opt,p),p,np.ones(len(p["x"]),bool))
    models=trial.context(files)
    rows=[]
    with match.native(files) as court:
        for case in examples(role,files):
            for key,cut,tape,view,event in trial.samples(case,court,models,role=="next"):
                (_,_,_),point,t,meta,_=case
                u=control(opt,model,view,meta["r"]["choice"]["f"],tape,choice)
                result=court.run(cut,{name:match.env.fixed(v) for name,v in u.items()})
                before=result["stock"]
                n=min(len(before["q"]),match.check_start(point,meta,t))
                np.testing.assert_allclose(before["q"][:n],[o[2][:5] for o in point["obs"][t:t+n]],
                                         atol=1.e-7,rtol=0.)
                lost=bool(before["grades"][0]["win"]!=event["near_landed"])
                if lost:
                    assert role=="next" and key[0] in (5,6) and event["near_landed"]
                rows.append(dict(index=key,k=view.k,n=n,lost=lost,results=result))
                print(role,key,n,lost,*[int(v["grades"][0]["win"]) for v in result.values()],
                      round(process_time()-start,2),flush=True)
        match.store(ROOT/(role+".json.gz"),files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7700)
    run(sys.argv[1])
