"""Reissue the enrolled offers and distinguish successful, delayed and absent starts."""
from collections import Counter
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import ready_images78 as study
from .ready_images78 import ROOT,ROLES,SETS,audit,delivery

OUT=ROOT/"summary.json"


def earlier(room,files):
    path=ROOT.parent/"cl2049_desk_stress"/f"mjpg-same-{room['i']}.json.gz"
    files.add(path)
    earlier=delivery.read(path)
    count=0
    for row,h in zip(room["groups"]["legacy"],earlier["histories"]["carry"],strict=True):
        original=earlier["rows"][h["row"]]
        assert row["before"]==h["before"] and row["after"]==h["after"]
        for k in original.keys()&row.keys():
            assert row[k]==original[k],(room["i"],row["j"],k)
        count+=1
    return count


def vision(rows):
    records=Counter()
    waits=Counter()
    last=[]
    for r in rows:
        reason="waiting" if not r["active"] else ("opening" if not r["combined"] else "earned")
        waits[reason]+=1
        for v in r["log"]:
            t=v[0]
            for event in v[4]:
                assert event["stamp"]<=event["processed"]<=t
                p=event["wrist_processed"]
                if p is not None:
                    assert event["wrist_stamp"]<=p<=t
                if t>.30:
                    continue
                records["early"]+=1
                seen=event["ball"] is not None
                fresh=event["wrist"] is not None and not event["wrist_repeated"]
                records["side"]+=int(seen)
                records["fresh"]+=int(fresh)
                records["both"]+=int(fresh and seen)
                last.append(t-event["stamp"])
    return dict(starts=waits,packets=records,host_age_s=np.percentile(last,[50,95,100]).tolist())


def load(mode,files,partial=False):
    rooms=[]
    for i in range(SETS[mode]):
        path=ROOT/f"{mode}-{i}.json.gz"
        if partial and not path.exists():
            continue
        d=delivery.read(path)
        assert d["mode"]==mode and d["i"]==i
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        files.add(path)
        files.update(map(Path,d["pins"]))
        assert set(d["groups"])==set(ROLES)
        for rows in d["groups"].values():
            assert [(r["i"],r["j"]) for r in rows]==[(i,j) for j in range(8 if mode=="desk" else 6)]
        if mode=="desk":
            assert earlier(d,files)==8
        rooms.append(d)
    return rooms


def collect(rooms):
    groups={k:[r for room in rooms for r in room["groups"][k]] for k in ROLES}
    return dict(groups=groups,renders=sum(r["renders"] for r in rooms),cpu=sum(r["cpu"] for r in rooms))


def study_panel(mode,files,partial=False):
    all_data=collect(load(mode,files,partial))
    checked=audit.check(all_data,*study.app.weights())
    summary=audit.summarize(all_data)
    summary.update(checked=checked,renders=all_data["renders"],cpu=all_data["cpu"],
              early={k:vision(rows) for k,rows in all_data["groups"].items()})
    print(mode,checked,{k:v["combined"] for k,v in summary["all"]["data"].items()},flush=True)
    return summary


def grade(data):
    checks={}
    for k in ("legacy","frozen"):
        def diff(mode):
            a,b,c=data[mode]["all"]["pairs"][k]["combined"][:3]
            return dict(pairs=b["net"]>0,omitted=b["omitted"]>0,
                        openings=a["net"]>=0,triples=c["net"]>=0)
        checks[k]={mode:diff(mode) for mode in SETS}
    return checks


def run():
    t=process_time()
    files={Path(__file__),*(Path(m.__file__) for m in
          (study,audit,audit.audit,audit.audit.base,audit.audit.audit,study.app,study.play,delivery))}
    data={mode:study_panel(mode,files) for mode in SETS}
    checks=grade(data)
    print(checks)
    total=sum(v["cpu"] for v in data.values())+process_time()-t
    with OUT.open("x") as f:
        json.dump(dict(panels=data,checks=checks,pins=delivery.pins(files),cpu=total),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
