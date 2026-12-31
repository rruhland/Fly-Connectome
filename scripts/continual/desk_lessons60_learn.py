"""Fit a reactive rate difference where robust teachers have a useful answer."""
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import desk_lessons60_bank as bank, desk_lessons60_live as control
from .desk_lessons60_bank import ROOT, sample, delivery, live
from .desk_lessons60_live import policy

PLAN=ROOT/"ACQUIRE.md"
DATA=ROOT/"practice.json.gz"
TEACHER=ROOT/"teacher.json.gz"


class Instruction(control.Session):
    """Force an offline example only while its reviews permit it."""
    def labels(self,first,last,tape):
        self.actions=tape[first:last,1:4]
        self.examples=[]
        self.first=first

    def map(self,x,prior,ref,rate):
        j=len(self.examples)
        if j>=len(self.actions):
            return prior
        desired=self.actions[j]-ref
        np.testing.assert_array_equal(desired,policy.field_rates.bound(desired,ref,rate))
        self.examples.append((x,prior,desired))
        return desired


def expose(rows,labels):
    params=np.load(bank.previous.MOTOR)["params"]
    kernel=bank.kernels()[0]
    features=[]
    logs=[]
    for i,(which,u,a,b) in enumerate(zip(labels["active"],labels["commands"],
             labels["initial"],labels["final"],strict=True)):
        r=rows[which]
        k,j=r["i"],r["j"]
        assert k*bank.N+j==which
        actor=live.prior.player("curve")
        actor.restore(r["before"])
        a,b=np.array(a),np.array(b)
        old,new=[int(x[:,1].min()) for x in (a,b)]
        higher=new>old
        for demo in ([False,True] if higher else [False]):
            tape=np.array(u if demo else r["command"])
            agent=control.agent(actor,params,factory=Instruction)
            agent.labels(r["start"],r["end"],tape)
            p,x=bank.families(k,"training")
            sense=bank.camera(k,j,"training",x[j])
            result,_=sample.play(p[j],kernel,sense,agent)
            assert result["start"]==r["start"]
            if not demo:
                assert result["command"]==r["command"] and result["combined"]==r["combined"]
            n=len(agent.examples)
            assert n==min(r["end"],result["end"])-r["start"]
            np.testing.assert_array_equal(np.array(result["command"])[:r["start"]+n],
                                          tape[:r["start"]+n])
            # Anchor previously successful movement. Score only mechanical gains,
            # requiring the responsive camera to preserve the extra nominal lift.
            use=demo and result["combined"]>r["combined"]
            w=(1.+min(2,new-old)) if use else (.4 if old else .12)
            if higher and not demo:
                w=.04
            if use or not demo:
                for z,prior,aim in agent.examples:
                    features.append((z,agent.state,aim-prior,w,i,int(demo)))
            logs.append(dict(i=i,k=k,j=j,demo=demo,before=r["combined"],prior=old,after=new,
                     responsive=result["combined"],motion=n,intended=r["end"]-r["start"],used=use))
        if i%15==0:
            print(i,len(features),sum(v["used"] for v in logs),round(process_time(),2),flush=True)
    return [np.array(v) for v in zip(*features,strict=True)],logs


def main():
    t=process_time()
    files={DATA,TEACHER,Path(__file__),PLAN,Path(bank.__file__),Path(control.__file__),
           Path(policy.__file__),Path(policy.field_rates.__file__)}
    data=delivery.read(DATA)
    lessons=delivery.read(TEACHER)
    (x,state,delta,w,identity,used),logs=expose(data["rows"],lessons)
    assert len(logs)==len(lessons["active"])+sum(r["demo"] for r in logs)
    corpus=ROOT/"examples.npz"
    with corpus.open("xb") as f:
        np.savez_compressed(f,x=x,state=state,delta=delta,w=w,identity=identity,used=used)
    files.add(corpus)
    metrics={}
    for mode in ("full","erase"):
        z=policy.context(x,state,mode)
        m=policy.train(z,delta,w)
        path=ROOT/f"{mode}.npz"
        m.save(path)
        files.add(path)
        pred=m.expose(z)@m.output
        metrics[mode]=dict(magnitude=float(np.mean(abs(pred))),
            altered=int((abs(pred)>.5).any(axis=1).sum()),samples=len(x),
            weighted_mae=float(np.average(abs(pred-delta).mean(1),weights=w)))
    out=dict(logs=logs,metrics=metrics,pins=delivery.pins(files),cpu=data["cpu"]+lessons["cpu"]+process_time()-t)
    print(metrics,out["cpu"])
    with (ROOT/"fit.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
