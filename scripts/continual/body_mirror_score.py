"""CL2003. Measure pretrained and online mirroring on public SO-101 motions."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import process_time
from copy import deepcopy
import numpy as np

from . import body_mirror as model, echo_rate_sources as source
from .echo_rate_sources import law,desk
from . import echo_rate_score as previous

ROOT=Path("artifacts/cl2003_body_mirror")
PLAN=ROOT/"PROTOCOL.md"
OUT=ROOT/"history.json.gz"
REPORT=ROOT/"summary.json"
DONORS=("cold","table","large","public")


def motion(prior,tape,update,split=False):
    t,sent,q,u=tape
    learner=model.Response(prior,model.ZERO,t[0])
    snapshot=deepcopy(prior)
    mixed,roll=[],[]
    for i,ref in enumerate(u):
        learner.acknowledge(ref,sent[i])
        when=t[i]+1./30.
        mixed.append(learner.predict(when))
        roll.append(snapshot.predict(learner.issues,when))
        learner.feedback(q[i+1],t[i+1],learn=update)
    return np.array(mixed),np.array(roll)


def lag(delay,tape):
    _,_,q,u=tape
    current=deepcopy(delay)
    out=[]
    for i in range(len(u)):
        out.append(current.predict(u[:i+1]))
        delay.observe(u[:i+1],q[i+1])
    return np.asarray(out)


def closed(model,tape):
    t,sent,q,u=tape
    fixed=deepcopy(model)
    fixed.mode="fixed"
    fixed.begin(q[0],np.zeros(3),t[0])
    out=[]
    for i,r in enumerate(u):
        predict=fixed.forecast(r,sent[i],t[i]+1./30.)
        out.append(predict)
        fixed.measure(predict,t[i+1])
    assisted=previous.stream(model,tape)
    return np.asarray(out),assisted


def exercise(target,init):
    runs={"hold":[q[:-1] for _,_,q,_ in target]}
    # A held feedback value is a one-step reference only. A true free
    # rollout at rest must output zero across the whole attempt.
    runs["zero"]=[np.zeros_like(q[:-1]) for _,_,q,_ in target]
    delays=model.Delay()
    runs["lag"]=[lag(delays,tape) for tape in target]
    for role in DONORS:
        key="response_"+role
        w=np.array(init[key])[:,:9]
        for mode in ("fixed","reset","carry","split"):
            prior=model.Curve(w,split=mode=="split")
            free,online=[],[]
            for tape in target:
                if mode=="reset":
                    prior=model.Curve(w)
                live,frozen=motion(prior,tape,mode!="fixed")
                free.append(frozen)
                online.append(live)
            runs["online_"+role+"_"+mode]=online
            runs["roll_"+role+"_"+mode]=free
        for mode in ("fixed","reset","carry"):
            base=law.Memory(init[role],mode=mode)
            grades=[]
            for tape in target:
                if mode=="reset":
                    base=law.Memory(init[role],mode=mode)
                grades.append(closed(base,tape))
            a,b=map(list,zip(*grades,strict=True))
            runs["recur_"+role+"_"+mode]=a
            runs["step_"+role+"_"+mode]=b
    return runs,delays


def selections(tapes):
    n=[len(u) for t,s,q,u in tapes]
    t=np.concatenate([np.arange(k) for k in n])
    attempt=np.repeat(np.arange(len(n)),n)
    deltas=[np.diff(u,axis=0,prepend=np.zeros((1,3))) for *_,u in tapes]
    after=[]
    for d in deltas:
        prior=np.zeros(3)
        passed=-10
        for j,r in enumerate(d):
            if (r*prior<0).any():
                passed=j
            after.append(j-passed<4)
            prior=np.where(abs(r)>0.,r,prior)
    du=np.concatenate(deltas)
    held=~du.any(axis=1)
    return dict(all=t>=0,first=t<5,last_eight=attempt>=10,open_eight=(attempt>=10)&(t<5),
                initial=attempt==0,held=held,changed=~held,reversed=np.array(after)),attempt


def score(tapes,series):
    masks,index=selections(tapes)
    target=np.vstack([q[1:] for t,s,q,u in tapes])
    scale=desk.LEVER*desk.TICK
    def diff(seq):
        return np.vstack([np.diff(y,axis=0,prepend=np.zeros((1,3))) for y in seq])
    actual=diff([q[1:] for t,s,q,u in tapes])
    scores={}
    for name,run in series.items():
        y=np.vstack(run)
        assert y.shape==target.shape and np.isfinite(y).all()
        e=y-target
        v=diff(run)-actual
        if name=="hold" or name.startswith("step_"):
            # These are made from each measured previous q. Their estimated
            # next increment is y minus that measurement.
            v=e
        def grade(use):
            pos=e[use]
            move=v[use]
            ae=np.abs(pos)
            return dict(n=len(pos),mae=float(ae.mean()),by_axis=ae.mean(axis=0).tolist(),
                        joint_rms=float(np.sqrt((pos*pos).mean())),p95=float(np.percentile(ae,95)),
                        lift_mm=float(np.abs(pos@scale).mean()),
                        delta=float(np.abs(move).mean()),delta_mm=float(np.abs(move@scale).mean()),
                        near=int((ae.max(axis=1)<=2.).sum()),peak=float(ae.max()))
        scores[name]={k:grade(v) for k,v in masks.items()}
        scores[name]["episodes"]=[grade(index==i)["mae"] for i in range(len(tapes))]
    return scores


def main():
    t0=process_time()
    data=json.loads(gzip.decompress(previous.OUT.read_bytes()))
    tapes=list(source.target())
    runs,delays=exercise(tapes,data["acquired"])
    scores=score(tapes,runs)
    for role in DONORS:
        for mode in ("carry","reset","fixed"):
            key=role+"_"+mode
            code="step_"+key
            assert abs(scores[code]["all"]["mae"]-data["scores"][key]["all"]["mae"])<1.e-10
        for method in ("fixed","carry","split"):
            key="roll_"+role+"_"+method
            common="roll_"+role+"_reset"
            if method=="fixed":
                for a,b in zip(runs[key],runs[common],strict=True):
                    np.testing.assert_array_equal(a,b)
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in (
          PLAN,Path(__file__),previous.OUT,Path(previous.__file__),Path(model.__file__),
          Path(source.__file__),Path(law.__file__),Path(desk.__file__),Path(desk.desk.__file__),
          Path("scripts/continual/opening_replay.py"))}
    pins[desk.desk.SOURCE]=desk.desk.inputs()[3][desk.desk.SOURCE]
    history=dict(pins=pins,runs={k:[y.tolist() for y in seq] for k,seq in runs.items()})
    with OUT.open("xb") as fp:
        fp.write(gzip.compress(json.dumps(history,allow_nan=False,separators=(",",":")).encode(),
                               compresslevel=6,mtime=0))
    pins[str(OUT)]=sha256(OUT.read_bytes()).hexdigest()
    for k,d in scores.items():
        if k.startswith("step") or k.startswith("online"):
            continue
        print(k,*[round(d[j]["mae"],3) for j in ("all","first","last_eight","held","reversed")],
              round(d["all"]["lift_mm"],2))
    with REPORT.open("x") as f:
        json.dump(dict(pins=pins,scores=scores,lag=[delays.estimate(i) for i in range(3)],
                       cpu=process_time()-t0),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
