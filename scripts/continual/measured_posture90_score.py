"""Re-derive movement, memory and all grades. Include every wait."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import measured_posture90_panel as panel
from .measured_posture90_panel import ROOT,NAMES,ROLES,trial,play,delivery
from .joint_clock87_panel import audit

OUT=ROOT/"summary.json"


def replay(d,params):
    n=0
    practice,old,weights=params
    name=d["name"]
    expected=[(i,j) for i in range(d["start"],d["stop"]) for j in range(6 if name=="new" else 8)]
    assert sorted(d["groups"])==sorted(ROLES)
    for key,rows in d["groups"].items():
        assert [(r["i"],r["j"]) for r in rows]==expected
        for idx,r in enumerate(rows):
            if not r["j"]:
                ctrl=panel.Agent(key,practice,old)
                delay=panel.source(name,r["i"])[-1]["delay"]
                if key!="previous":
                    assert r["command"]==d["groups"]["carry"][idx]["command"]
                    assert r["stance"]==[0,0,0]
            assert r["trace"]==ctrl.pose.save() and r["before"]==ctrl.motor.save()
            target=ctrl.pose.propose()
            assert target.tolist()==r["stance"]
            agent=play.player(ctrl.motor,weights,target)
            with trial.exchange(delay):
                reading,commands=audit.audit.audit.reissue(r["log"],agent)
            assert commands==r["command"]
            assert json.loads(json.dumps(play.live.records.bank.pack(reading)))==r["reading"]
            for k,v in ctrl.commit(r,reading,target).items():
                assert r[k]==v,(k,key,idx)
            u=np.vstack([np.zeros(3),np.asarray(commands)[:,1:4]])
            assert np.max(abs(u+target))<=34 and np.max(abs(u))<=34
            v=np.diff(u[:1+r["end"]],axis=0)
            assert np.max(abs(v),initial=0)<=8
            assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))),initial=0)<=4
            assert not np.any(np.diff(u[r["end"]:],axis=0))
            for k,h in (("combined",.045),("combined50",.05),("small",.025)):
                assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[k]
            n+=len(commands)
    return n


def assess(name,files,params):
    parts=[0,16] if name=="new" else [0]
    groups={r:[] for r in ROLES}
    count=unique=0
    cost=0.
    for start in parts:
        f=ROOT/f"{name}-{start}.json.gz"
        d=delivery.read(f)
        assert d["name"]==name and d["start"]==start
        assert d["stop"]==start+(16 if name=="new" else 8)
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        count+=replay(d,params)
        files.add(f)
        files.update(map(Path,d["pins"]))
        for key,rows in d["groups"].items():
            groups[key].extend(rows)
        cost+=d["cpu"]
        unique+=d["unique"]
    summary=audit.summarize(dict(groups=groups))
    summary.update(reads=count,unique=unique,cpu=cost)
    pairs=summary["all"]["pairs"]
    opening,two,three=pairs["neutral"]["combined"][:3]
    summary["checks"]=dict(pair=two["net"]>0,omitted=two["omitted"]>0,opens=opening["net"]>=0,
                triples=three["net"]>=0,vs_first=pairs["first"]["combined"][1]["net"]>0,
                measured=pairs["requested"]["combined"][1]["net"]>0)
    for role,rows in groups.items():
        s=summary["all"]["data"][role]
        s["absolute_achieved"]=np.abs([r["prep"]["settled"] for r in rows]).mean(axis=0).tolist()
        s["entry_error"]=np.abs([np.subtract(r["stance"],r["prep"]["settled"])
                                for r in rows]).mean(axis=0).tolist()
        if role!="previous":
            selected=[r for r in rows if r["trace"][0]]
            if selected:
                err=[]
                m=panel.reader.Memory(params[0])
                for r in selected:
                    m.n,m.incoming,m.extra=r["trace"][:3]
                    err.append(abs(m.predict()-r["prep"]["settled"]))
                s["achieved_error_vs_goal"]=np.mean(err,axis=0).tolist()
        s["by_index"]=[[sum(r["combined"]>=n for r in rows if r["j"]==j) for n in (1,2,3)]
                        for j in range(6 if name=="new" else 8)]
    print(name,count,{k:v["combined"] for k,v in summary["all"]["data"].items()},
          summary["checks"],flush=True)
    return summary


def run():
    t=process_time()
    params=panel.load()
    files={Path(__file__),Path(panel.__file__),*(Path(m.__file__) for m in
             (audit,audit.audit,audit.audit.audit,audit.audit.base,play,delivery))}
    panels={name:assess(name,files,params) for name in NAMES}
    cost=sum(x["cpu"] for x in panels.values())+params[0]["cpu"]+params[0]["acquire"]
    desk=sum(all(v["checks"][k] for k in ("opens","pair","triples")) for name,v in
               panels.items() if name!="new")
    ok=all(panels["new"]["checks"][k] for k in ("opens","omitted","triples","vs_first"))
    cost+=process_time()-t
    print(cost,desk,ok)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,desk=desk,fresh=ok,passes=desk>=2 and ok,
                       cpu=cost,pins=delivery.pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
