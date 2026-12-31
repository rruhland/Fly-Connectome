"""Rebuild every paired sensor and memory history. The learner never receives a grade."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import return_cycle65_live as panel, desk_stress49_score as assessment
from .return_cycle65_live import practice,ROOT,bank,delivery,live
from .desk_stress49_score import prior,base,audit

SCOPES=("shift","proxy-same")


def replay(data):
    fit=practice.read()
    params=np.load(bank.prior.previous.MOTOR)["params"]
    ticks=0
    for k,rows in data["groups"].items():
        assert len(rows)==data["rooms"]*(6 if data["rooms"]==24 else 8)
        for i,row in enumerate(rows):
            if row["j"]==0:
                state=panel.model(k,fit)
            assert row["before"]==state.save()
            policy=panel.issue(k,state,params)
            reading,commands=audit.reissue(row["log"],policy)
            assert commands==row["command"]
            assert json.loads(json.dumps(live.records.bank.pack(reading)))==row["reading"]
            if k!="older":
                assert policy.drive.error==row["error"]
            panel.finish(k,state,reading)
            assert row["after"]==state.save()
            for name,h in (("combined",.045),("combined50",.050),("small",.025)):
                assert base.score.streak(row["hits"][:len(row["clearance"])],row["clearance"],h)==row[name]
            ticks+=len(commands)
    assert ticks==data["ticks"]
    return ticks


def stats(history):
    r=base.grade(history,True)
    r["small"]=[sum(v["small"] for v in history),
                *(sum(v["small"]>=n for v in history) for n in base.REACH)]
    pairs=[e for v in history for e in v["error"]]
    if pairs:
        r["prediction"]=dict(checked=len(pairs),mae=np.abs(pairs).mean(axis=0).tolist())
    return r


def panel_score(scope,files):
    src=ROOT/(scope+".json.gz")
    files.add(src)
    data=delivery.read(src)
    count=replay(data)
    groups=data["groups"]
    phases={name:{k:stats([row for row in rows if keep(row["j"])]) for k,rows in groups.items()}
            for name,keep in (("all",lambda j:True),("first",lambda j:j==0),("later",lambda j:j>0))}
    pairs={k:prior.contrast(groups["carry"],rows) for k,rows in groups.items() if k!="carry"}
    all_groups=phases["all"]
    checks={k:assessment.check(all_groups["carry"],all_groups[k],d) for k,d in pairs.items()}
    print(scope,count,{k:d["combined"] for k,d in all_groups.items()},flush=True)
    return dict(measured=phases,pairs=pairs,criteria=checks,reads=count,cpu=data["cpu"])


def main():
    t=process_time()
    intake=ROOT/"screen.json"
    a=json.loads(intake.read_bytes())
    assert delivery.pins(map(Path,a["pins"]))==a["pins"]
    files={Path(__file__),intake,Path(panel.__file__),Path(assessment.__file__),
           *[Path(m.__file__) for m in (audit,prior,base,base.score,prior.timing)]}
    groups={k:panel_score(k,files) for k in SCOPES}
    total=sum(d["cpu"] for d in groups.values())+a["cpu"]+process_time()-t
    print("CPU",total)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(panels=groups,pins=delivery.pins(files),cpu=total),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
