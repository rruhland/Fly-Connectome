"""Independent scalar receipt replay and re-integration of the timing stress."""
from collections import Counter
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import keep_motion135_clock as trial,clock_power132_score as compare
from .keep_motion135_clock import earlier,PROFILE,panel,times,delivery,ROOT,KEYS,CASES,clock
from .clock_power132_score import verify
from .clock_power132_verify import reader,shadow

OUT=ROOT/"summary.json"


def scalar(skill):
    controller,bound=verify.controller(PROFILE)
    class Player(controller):
        stamp_control=None
        def _command(self,obs,ref,q,dq,cue):
            proposed=super()._command(obs,ref,q,dq,cue)
            if self.stamp_control!=cue.stamp:
                self.arrived=obs.time
                self.stamp_control=cue.stamp
            base=[round(x/verify.TICK) for x in proposed[1:4]]
            # Independent scalar form for the learned age features. Constant
            # proposal part is zero by construction for this family.
            g=min(1.6,max(0.,((obs.time-self.arrived)-.038)/.097))
            x=[base,self.rate,[b-c for b,c in zip(ref,q,strict=True)],dq]
            common=[sum(v)*1./3. for v in x]
            u=[]
            for i in range(3):
                own=[v[i] for v in x]
                phi=own+common+(own+[0.]*4 if not i else [0.]*4+own)
                charge=0.
                for a,b in zip(phi,skill.extra[8:],strict=True):
                    charge+=a*b
                step=bound(base[i]+.18*g*charge,ref[i],self.rate[i])
                u.append(step*verify.TICK)
            return (proposed[0],*u,proposed[-1])
    return Player,bound


def public(skill,entry,row,attempt):
    memory=shadow.Memory(face=tuple(entry["before"]))
    player,bound=scalar(skill)
    actor=player(dict(verify.frozen(),face=skill.filter.w),memory,"face_only")
    actor.drive.memory.mode=skill.filter.mode
    exchanges=row["record"]["exchanges"]
    with patch.object(shadow.base,"_bound",bound):
        for n,step in enumerate(attempt.steps):
            obs,receipt=step.observation,step.receipt
            req=actor.predict(shadow.public(obs),idle_gap=bool(receipt and exchanges[n].get("idle_gap")))
            if receipt is None:
                assert req.ended and req.reason=="expired" and not any(req.change)
                continue
            assert req.enabled==obs.active and not req.ended
            assert tuple(a+b for a,b in zip(obs.ref,req.change,strict=True))==receipt.issued
            actor.accept(receipt)
    assert actor.trigger==entry["cue"] and actor.drive.errors==entry["errors"]
    if attempt.eligible and skill.filter.mode=="carry":
        skill.filter.restore(actor.drive.memory.save())
    assert skill.filter.save()==entry["after"]
    return len(attempt.steps)


def examine(name,i,files):
    path=trial.path(name,i)
    d=delivery.read(path)
    models,_,pins,extra=trial.ingredients()
    assert (name,i,pins,extra)==(d["name"],d["i"],d["pins"],d["earlier"])
    files.update({path,*map(Path,pins),*map(Path,extra["files"])})
    p,_,config=times.room(name,i)
    agents={k:panel.Skill(k,models) for k in KEYS}
    groups={k:[] for k in KEYS}
    checks=Counter()
    for j,unit in enumerate(d["trials"]):
        cohorts={}
        for key,skill in agents.items():
            lesson=unit["roles"][key]
            idx=lesson["index"]
            row=unit["paths"][idx]
            assert lesson["before"]==skill.filter.save()
            if row["record"] is None:
                assert not row["active"] and lesson["before"]==lesson["after"]
                groups[key].append(dict(i=i,j=j,steps=[],updated=False,**row))
                continue
            if idx not in cohorts:
                record=reader.parse(row["record"])
                cohorts[idx]=record,verify.recover(p[j],config[j],j,row,record)
                checks["paths"]+=1
            attempt,measured=cohorts[idx]
            checks["reads"]+=public(skill,lesson,row,attempt)
            if measured["receipts"]:
                u=np.vstack([[0.]*3,measured["receipts"]])
                v=np.diff(u,axis=0)
                assert np.max(abs(v))<=PROFILE[0]
                assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))))<=PROFILE[1]
            groups[key].append(dict(i=i,j=j,**measured,updated=lesson["before"]!=lesson["after"],
                    **{k:v for k,v in row.items() if k!="record"}))
    return groups,checks,d["cpu"]


def audit(name):
    t=process_time()
    files={Path(__file__),Path(verify.__file__),Path(compare.__file__),
           Path(compare.align.__code__.co_filename),Path(verify.shadow.__file__),
           Path(verify.build.__file__),verify.build.PRIOR,verify.build.ACQUIRED}
    data={k:[] for k in KEYS}
    cpu=0.
    checks=Counter()
    for i in range(times.COUNTS[name]):
        rows,work,cost=examine(name,i,files)
        for key,result in rows.items():
            data[key].extend(result)
        checks.update(work)
        cpu+=cost
    stats={k:compare.summary(rows) for k,rows in data.items()}
    changes={k:compare.relative(data["carry"],rows) for k,rows in data.items() if k!="carry"}
    print(name,checks,[(s["all"]["count"],round(s["motion"]["hold"]["face_mm"][0],2))
                    for s in stats.values()],flush=True)
    with (ROOT/f"results-{name}.json").open("x") as f:
        json.dump(dict(stats=stats,contrasts=changes,checks=checks,cpu=cpu+process_time()-t,
                  pins=delivery.pins(files)),f,allow_nan=False,indent=2,default=lambda x:x.item())
        f.write("\n")


def join():
    files={Path(__file__)}
    d=earlier.replay.read_json(earlier.OUT,files)
    cpu=d.pop("cpu")
    d.pop("pins")
    groups={}
    for name in CASES:
        item=earlier.replay.read_json(ROOT/f"results-{name}.json",files)
        item.pop("pins")
        cpu+=item.pop("cpu")
        groups[name]=item
    with OUT.open("x") as f:
        json.dump(dict(**d,panels=groups,cpu=cpu,pins=delivery.pins(files)),f,
                   allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    for key in sys.argv[1:]:
        join() if key=="join" else audit(key)
