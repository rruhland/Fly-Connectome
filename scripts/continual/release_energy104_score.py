"""Audit public reissue, grader and physical counterfactuals separately."""
from time import process_time
from pathlib import Path
import json
import numpy as np

from . import release_energy104 as app, release_energy104_teacher as scope
from .release_energy104 import H,ROLES,ROOT,trial,play,previous,delivery,teacher
from .release_energy104_teacher import check

REPORT=ROOT/"summary.json"
PROOFS=ROOT/"public.json"
audit=trial.audit.audit.audit


def read(src,files):
    d=delivery.read(src)
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files.update(map(Path,d["pins"]))
    files.add(src)
    return d


def series(data):
    n=0
    weights=previous.app.weights()[1]
    for role in ROLES:
        rows=data["groups"][role]
        assert [(r["i"],r["j"]) for r in rows]==list(np.ndindex(8,8))
        with trial.exchange(trial.SETS["shared"][1]):
            for r in rows:
                if r["j"]==0:
                    a=app.player(role)
                assert a.save()==r["before"]
                reading,v=audit.reissue(r["log"],play.player(a,weights,np.zeros(3)))
                assert r["command"]==v
                assert r["reading"]==json.loads(json.dumps(play.live.records.bank.pack(reading)))
                check.validate(np.array(v),r["start"],r["end"],4)
                for k,h in (("combined",.045),("combined50",.05),("small",.025)):
                    assert r[k]==play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)
                app.learn(a,role,reading)
                assert a.save()==r["after"]
                n+=len(v)
    return n


def contrast(a,b):
    assert [(r["i"],r["j"]) for r in a]==[(r["i"],r["j"]) for r in b]
    ans=[]
    for n in (1,2,3):
        left,right=[np.array([r["combined"]>=n for r in rows]) for rows in (a,b)]
        ans.append(dict(gained=int((left&~right).sum()),lost=int((right&~left).sum())))
    return ans


def stats(rows):
    active=[r for r in rows if r["active"]]
    contact=[r for r in rows if r["hits"]]
    lead=[1000*(r["hits"][0][3]-r["start"]/30) for r in active if r["hits"]]
    speed=[r["hits"][0][5] for r in contact]
    frames=[r["log"][0][4] for r in rows]
    n=len(rows)
    return dict(n=n,active=len(active),late=sum(t<=0 for t in lead),updates=sum(
                r["before"]!=r["after"] for r in rows),contact=len(contact),
                side=sum(any(f["ball"] is not None for f in v) for v in frames),
                wrist=sum(any(f["wrist"] is not None for f in v) for v in frames),
                lead_ms=None if not lead else float(np.median(lead)),
                closing=None if not speed else float(np.median(speed)),
                measured=np.mean([r["measured"] for r in rows],axis=0).tolist(),
                issued=np.mean([r["issued"] for r in rows],axis=0).tolist(),
                coast=float(np.mean([r["coast"] for r in rows])),
                **{key:[sum(r[key]>=i for r in rows) for i in (1,2,3,4,8)]
                    for key in ("combined","combined50","small")})


def splits(rows):
    return dict(all=stats(rows),constant=stats(rows[:32]),variable=stats(rows[32:]),
                first=stats(rows[::8]),later=stats([r for r in rows if r["j"]]))


def public():
    tick=process_time()
    cost=0.
    files={Path(__file__),Path(check.__file__),Path(audit.__file__)}
    result={}
    for h in H:
        d=read(ROOT/f"height-{h}.json.gz",files)
        total=series(d)
        assert d["height"]==h
        groups=d["groups"]
        if not h:
            original=groups
        cost+=d["cpu"]
        new={k:splits(v) for k,v in groups.items()}
        print(h,total,[new[k]["all"]["combined"] for k in ROLES],flush=True)
        new.update(groups=contrast(groups["carry"],groups["frozen"]),reads=total,
            gaps=np.percentile(d["gaps"],[0,50,100]).tolist(),
            changes={k:contrast(rows,original[k]) for k,rows in groups.items()})
        result[h]=new
    with PROOFS.open("x") as f:
        json.dump(dict(panels=result,cpu=cost+process_time()-tick,pins=delivery.pins(files)),
                 f,allow_nan=False,indent=2)
        f.write("\n")


def combine():
    tick=process_time()
    d=json.loads(PROOFS.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files={Path(__file__),Path(scope.__file__),PROOFS,*map(Path,d["pins"]),check.OUT}
    physical=json.loads(check.OUT.read_bytes())
    assert delivery.pins(map(Path,physical["pins"]))==physical["pins"]
    panels={0:physical["panels"]["shared"]["scores"]}
    cost=d["cpu"]
    for h in H[1:]:
        obj=read(ROOT/f"scope-{h}.json.gz",files)
        rows=obj["rows"]
        cost+=obj["cpu"]
        assert obj["height"]==h and [(r["i"],r["j"]) for r in rows]==list(np.ndindex(8,8))
        panels[h]={k:check.grade(part,4) for k,part in (("all",rows),
                            ("const",rows[:32]),("variable",rows[32:]))}
        print(h,[panels[h][k]["teacher"]["counts"][0] for k in ("all","const")],
              panels[h]["const"]["longer"]["pairs_held"])
    with REPORT.open("x") as f:
        json.dump(dict(panels=d["panels"],physics=panels,cpu=cost+process_time()-tick,
                  pins=delivery.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    import sys
    {"public":public,"combine":combine}[sys.argv[1]]()
