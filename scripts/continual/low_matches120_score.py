"""Every point, new action choice, recovery and paired comparison in CL2120."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import low_matches120_audit as audit,rally_boundary109_score as report
from .low_matches120_audit import app,study,ROLES,ROOT,N
from .low_matches120 import match,job

OUT=ROOT/"summary.json"


def usage(games,key):
    counts={}
    for g in games:
        choices={r.get("cue"):r for r in g["trials"] if r.get("branch")=="low"}
        legs=list(report.audit.score.records(g))
        for j,r in enumerate(legs):
            if r["branch"]!="low":
                continue
            item=choices.pop(r["tick"])
            if key=="reference":
                assert "low_prior" not in item
            group="used" if item.get("low_prior") else ("kept" if "low_prior" in item else "old")
            if group=="used":
                assert item["low_z"]>=app.low.TABLE
            d=counts.setdefault(group,dict(n=0,legal=0,hit=0,next=0,won_next=0))
            d["n"]+=1
            d["legal"]+=int(r["legal"])
            d["hit"]+=int(r["hit"])
            if r["legal"] and j+1<len(legs) and r["point"]==legs[j+1]["point"]:
                d["next"]+=1
                d["won_next"]+=int(legs[j+1]["legal"])
        assert not choices
    return counts


def grade(data,paired):
    valid={role:info["physical"]==0 and info["unsupported"]==0 and
           info["data"]["complete"]==N and info["data"]["replies"]>=.99
           for role,info in data.items()}
    x=data["carry"]["data"]
    def better(role):
        y=data[role]["data"]
        return bool(valid["carry"] and valid[role] and x["median"]>y["median"]
                and x["above_two"]>=y["above_two"] and x["zeros"]<=y["zeros"] and paired[role]["trim"]>0)
    return dict(valid=valid,acquisition=better("reference"),learning=better("frozen"),
            ambitious=bool(valid["carry"] and x["median"]>=30 and x["zeros"]<=1 and x["max"]>=100),
            measured=False)


def run():
    t=process_time()
    files=report.evidence.fileset(app)|{app.PLAN,study.declaration,study.manifest,app.LOCK,
       Path(__file__),*(Path(v.__file__) for v in (app,audit,report,report.paired,report.audit,
        report.earlier,audit.check,match,match.native,match.referee,match.feed,app.low))}
    data={}
    series={}
    with patch.multiple(report,N=N,ROOT=ROOT,ROLES=ROLES,study=study,app=app):
        for key in ROLES:
            series[key],data[key]=report.panel(key,files)
            data[key]["low"]=usage(series[key],key)
            assert sum(row["n"] for row in data[key]["low"].values())==data[key]["data"][
                  "branches"].get("low",{"n":0})["n"]
    diff={k:report.paired.matched(series["carry"],series[k]) for k in ROLES[1:]}
    checks=grade(data,diff)
    cost=sum(r["play"]+r["verification"] for r in data.values())+process_time()-t
    print(checks,cost,flush=True)
    match.write_once(OUT,dict(panels=data,paired=diff,checks=checks,cpu=cost,pins=job.pins(files)))


if __name__=="__main__":
    sys.setrecursionlimit(7900)
    run()
