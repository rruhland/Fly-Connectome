"""Equal-dose direct cohorts from actually paid stock and aligned mentors."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt513_consistent_teacher as teach
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT=teach.ROOT
FIT=ROOT/"fit.json"
phase,base,match=teach.phase,teach.base,teach.match
ROLES=("original","stock","aligned")


def additions(tape,age):
    chosen=[]
    g=tape["paid_instruction_groups"]
    for group in g:
        for i in group:
            r=tape["instruction"][i]
            if r["age"]!=age:
                continue
            b=tape["optical_body"][i]
            if i!=b["t"] or i!=r["t"] or not r["search_owned"]:
                raise ValueError("A pupil target was not physically used and actually paid")
            chosen.append((np.asarray(r["key"]), np.asarray(b["desired"][:5])-r["cheap"][:5]))
    return chosen


def fair_samples(group,n):
    # Evenly cover each achieved paid tape at the identical phase-specific dose.
    return [group[i] for i in np.linspace(0,len(group)-1,n,dtype=int)]


def fit():
    p=teach.seal()
    acquisition=_read(ROOT/"acquisition.json")
    if not acquisition["advance"]:
        raise ValueError("A consistently paid aligned lesson did not qualify")
    extra={role:[] for role in teach.MODES}
    ledger=[]
    for c in p["practice"]:
        native=[_read(teach.tape(c,r)) for r in teach.MODES]
        for age in range(5):
            add=[additions(a,age) for a in native]
            n=min(map(len,add))
            ledger.append(dict(id=c["id"],age=age,available=list(map(len,add)),trained=n))
            for role,bank in zip(teach.MODES,add):
                extra[role].extend((a,b,age) for a,b in fair_samples(bank,n))
    summary={}
    basekeys=base.bank()[1]
    with np.load(phase.WEIGHTS) as z:
        by_age,base_u=(z[k] for k in ("ages","targets"))
    for role in teach.MODES:
        X,U,A=zip(*extra[role])
        f=ROOT/f"{role}-paid.npz"
        np.savez_compressed(f,keys=np.vstack((basekeys,np.asarray(X))),
                            targets=np.vstack((base_u,np.asarray(U))),ages=np.r_[by_age,A])
        summary[role]=dict(path=str(f),hash=_hash(f),added=len(A),
                           counts=np.bincount(A,minlength=5).tolist())
    _write(FIT,dict(plan=_hash(teach.PLAN),acquisition=_hash(ROOT/"acquisition.json"),
                   dose=ledger,models=summary))
    print(summary,flush=True)


@lru_cache(maxsize=2)
def heads(role):
    f=_read(FIT)
    plan=f["models"][role]
    if f["plan"]!=_hash(teach.PLAN) or plan["hash"]!=_hash(Path(plan["path"])):
        raise ValueError("Trained student changed")
    with np.load(plan["path"]) as z:
        x,u,a=(z[k] for k in ("keys","targets","ages"))
    out={}
    for k in range(5):
        mask=a==k
        v=x[mask]
        out[k]=(cKDTree(v),v,u[mask])
    return out


class Student(phase.Player):
    def __init__(self,role):
        super().__init__("phased")
        if role!="original":
            self.heads=heads(role)


def native(c,shot,role):
    with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",Student):
        tape=base.local.court.native(c,shot,role)["record"]
    if not np.array_equal(tape["public_demonstration"][0]["q"],_read(base.source.PLAN)["ready"]):
        raise ValueError("Compared players received different court reset")
    return tape


def sentinel(stage):
    j=4
    p=phase.seal()
    c=p["assessment"][j]
    r=native(c,p["shots"][str(c["id"])],"original")
    prev=_read(phase.ROOT/f"streak-{j:02d}-phased.json.gz")["points"][0]
    keys=("actions","events","placements")
    exact={k:digest_json(r[k])==digest_json(prev[k]) for k in keys}
    if not all(exact.values()):
        raise ValueError("Ordinary TT503 sentinel broke exact native parity")
    _write(ROOT/f"student-sentinel-{stage}.json",dict(id=c["id"],exact=exact,
                legal=sum(x["legal"] for x in rally_outcomes(r["events"]))))


def path(i,role,older):
    return ROOT/("retention" if older else "held")/f"streak-{i:02d}-{role}.json.gz"


def play_stream(i,role,p,old=False):
    f=path(i,role,old)
    token=dict(plan=_hash(teach.PLAN),model=_hash(FIT),role=role,older=old)
    r=_read(f) if f.exists() else dict(**token,complete=False,returns=0,points=[])
    if any(r[k]!=v for k,v in token.items()):
        raise ValueError("Different frozen stream")
    count=match.verify_stream(r,p,i)
    while not r["complete"]:
        j=len(r["points"])
        c,shot=match.serve(p,i,j)
        g=native(c,shot,role)
        live=match.PointCounter(count)
        live.observe(g["events"])
        score=live.finish()
        credit=rally_outcomes(g["events"])
        if sum(v["legal"] for v in credit)!=len(score["counted_times"]):
            raise ValueError("Public reward/referee disagreement")
        r["points"].append(dict(point_index=j,card=c,shot=shot,actions=g["actions"],
                        events=g["events"],placements=g["placements"],**score))
        count=score["closing_count"]
        r.update(complete=score["reason"]=="arm_fault",returns=count)
        match.verify_stream(r,p,i)
        _write(f,r)
        print("retention" if old else "held",c["id"],role,count,score["reason"],flush=True)


def panel(p,ids,old):
    rows=[]
    for i in ids:
        grades={}
        fingerprint=[]
        for role in ROLES:
            f=phase.ROOT/f"streak-{i:02d}-phased.json.gz" if old and role=="original" else path(i,role,old)
            r=_read(f)
            if not r["complete"]:
                raise ValueError("Held streak was not completed")
            match.verify_stream(r,p,i)
            first=r["points"][0]
            b=first["placements"]["delivered"]
            fingerprint.append(arrival(first["events"],b[0]) if b else None)
            rr=[v for g in r["points"] for v in rally_outcomes(g["events"])]
            grades[role]=dict(legal=r["returns"],powered=sum(v["powered"] for v in rr),
                  winning=sum(v["won_on_return"] for v in rr),offered=bool(b),
                  first_paid=bool(b and b[0]["near_landed"]),first_touched=bool(b and b[0]["near_contact"]),
                  points=[len(g["counted_times"]) for g in r["points"]])
        rows.append(dict(index=i,id=p["assessment"][i]["id"],width=p["assessment"][i]["exposure"],
                         first_arrival_exact=len(set(fingerprint))==1,roles=grades))
    summary={}
    for role in ROLES:
        r=[q["roles"][role] for q in rows]
        scores=[v["legal"] for v in r]
        summary[role]=dict(scores=scores,total=sum(scores),median=median(scores),zero=scores.count(0),
                    powered=sum(v["powered"] for v in r),wins=sum(v["winning"] for v in r),
                    opens=sum(v["first_paid"] for v in r),offers=sum(v["offered"] for v in r))
    return dict(rows=rows,summary=summary)


def assess(core):
    p=teach.seal()
    if _read(FIT)["plan"]!=_hash(teach.PLAN):
        raise ValueError("Undeclared pupil")
    (ROOT/"held").mkdir(exist_ok=True);(ROOT/"retention").mkdir(exist_ok=True)
    base.source.motor.worker([core])
    sentinel("before")
    for i in range(len(p["assessment"])):
        for role in ROLES:
            play_stream(i,role,p)
    for i in p["retention"]:
        for role in teach.MODES:
            play_stream(i,role,phase.seal(),old=True)
    sentinel("after")
    a=panel(p,range(len(p["assessment"])),False)
    b=panel(phase.seal(),p["retention"],True)
    _write(ROOT/"results.json",dict(held=a,retention=b,fit=_hash(FIT)))
    print("held",a["summary"],"retention",b["summary"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","assess"))
    p.add_argument("--core",type=int,default=3)
    a=p.parse_args()
    fit() if a.mode=="fit" else assess(a.core)
