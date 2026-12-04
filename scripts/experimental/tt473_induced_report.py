"""Audit the self-induced second-ball distribution and frozen later-control test."""
from argparse import ArgumentParser
from collections import Counter
from statistics import median
from pathlib import Path

import numpy as np

from . import tt473_induced_receives as e, tt462_streak_witness as native
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=e.ROOT


def motion(r,i):
    p=r["point"];ds=p["placements"]["delivered"]
    return ds[i]["near_bounce"] if len(ds)>i else None


def receipt_shift(snapshot,start):
    a,b=motion(snapshot,1),motion(start,1)
    if b is None or a is None:
        return None
    return dict(ball_delta_m=(np.asarray(b["ball"])-a["ball"]).tolist(),
                velocity_delta_m_s=(np.asarray(b["velocity"])-a["velocity"]).tolist(),
                time_delta_s=b["time"]-a["time"])


def grade(rows):
    lengths=[r["point"]["closing_count"] for r in rows]
    pays=[e.receipts(r) for r in rows]
    return dict(starts=len(rows),legal_returns=sum(lengths),median=median(lengths),
                zero=lengths.count(0),at_least_five=sum(x>=5 for x in lengths),
                at_least_ten=sum(x>=10 for x in lengths),
                far_deliveries=sum(len(p) for p in pays),
                opening_delivered=sum(bool(p) for p in pays),
                opening_paid=sum(bool(p and p[0]["legal"]) for p in pays),
                second_offered=sum(len(p)>=2 for p in pays),
                second_paid=sum(len(p)>=2 and p[1]["legal"] for p in pays),
                second_powered=sum(len(p)>=2 and p[1]["powered"] for p in pays),
                second_win=sum(len(p)>=2 and p[1]["won_on_return"] for p in pays))


def summarize():
    p=_read(e.PLAN);model=_read(e.MODEL)
    data=_read(ROOT/"practice.json.gz")
    assert data["protocol"]==_hash(e.PLAN)==model["protocol"]
    assert model["practice"]==_hash(ROOT/"practice.json.gz")
    assert [r["assignment"] for r in data["rows"]]==p["training"]
    course=[]
    for o in data["rows"]:
        a=o["baseline"];c=o["assignment"]["card"]
        orig=_read(e.SOURCE/"candidate"/f"{c['index']:03d}.json.gz")["point"]
        original=dict(point=orig)
        changed=e.fingerprint(original,1)!=e.fingerprint(a,1)
        for r in o["trials"]:
            assert e.compare(a,r["played"])==r["compare"]
        course.append(dict(id=c["id"],alpha=o["assignment"]["alpha"],
                           baseline_legal_second=e.legal_second(a),
                           real_opening_command_shift=bool(a["trace"]["first"]),
                           actual_first_flight_same=e.fingerprint(original,0)==e.fingerprint(a,0),
                           exact_second_differs_from_alpha_zero=changed,
                           shifted_second_bounce=receipt_shift(original,a),
                           opening_was_legal=bool(e.receipts(a) and e.receipts(a)[0]["legal"]),
                           second_arrived=e.fingerprint(a,1) is not None,
                           nominal_score=a["point"]["closing_count"],level=o["level"],
                           attempts=len(o["trials"]),variation=o["target"] if o["level"]=="learned" else None))
    report=dict(model_sha256=_hash(e.MODEL),practice=course,
                learned_second_actions=model["learned"],training_points=len(course)+sum(r["attempts"] for r in course),
                physical_training_cpu_seconds=sum(r["baseline"]["cpu_s"]+sum(z["played"]["cpu_s"] for z in r["trials"])
                                                for r in data["rows"]),training_induced_active=sum(
                                                r["real_opening_command_shift"] and r["shifted_second_bounce"] is not None
                                                and r["exact_second_differs_from_alpha_zero"] for r in course))
    for s in ("held","controls"):
        f=ROOT/(s+".json.gz")
        if not f.exists():
            continue
        test=_read(f)
        assert test["model"]==_hash(e.MODEL)
        rows=test["rows"]
        assert [r["assignment"] for r in rows]==p[s]
        cases=[]
        for r in rows:
            a,b=(r[k] for k in ("before","after"))
            q=e.compare(a,b)
            assert q==r["comparison"]
            if s=="controls":
                c=r["assignment"]["card"]
                original=_read(e.SOURCE/"candidate"/f"{c['index']:03d}.json.gz")["point"]
                assert all(digest_json(a["point"][k])==digest_json(original[k])
                           for k in ("actions","events","placements"))
            stats=dict(id=a["id"],alpha=a["alpha"],changed_opening_mixture=bool(a["trace"]["first"]),
                       second_control_ticks=len(b["trace"]["second"]),exact_point=a["point"]["events"]==b["point"]["events"],
                       **q)
            cases.append(stats)
        report[s]=dict(rows=cases,before=grade([r["before"] for r in rows]),after=grade([r["after"] for r in rows]),
                       active=sum(r["second_control_ticks"]>0 for r in cases),
                       exact_second_saved=sum(r["exact_second"] and r["before"]==0 and r["after"]==1 for r in cases),
                       exact_second_lost=sum(r["exact_second"] and r["before"]==1 and r["after"]==0 for r in cases),
                       induced_openings=sum(r["changed_opening_mixture"] for r in cases))
    _write(ROOT/"results.json",report)
    return report


def reissue():
    r=summarize()
    target=None; label=None
    if r.get("held",{}).get("exact_second_saved",0):
        rows=_read(ROOT/"held.json.gz")["rows"]
        target=next((z["before"],z["after"]) for z in rows if z["comparison"]["exact_second"]
                    and z["comparison"]["before"]==0 and z["comparison"]["after"]==1)
        label="fresh true second-receive gain"
    elif r["learned_second_actions"]:
        rows=_read(ROOT/"practice.json.gz")["rows"]
        z=next((z for z in rows if z["level"]=="learned" and z["baseline"]["trace"]["first"]),None)
        if z is not None:
            target=(z["baseline"],z["trials"][-1]["played"]);label="induced practice rescue"
    if target is None:
        return
    ready=_read(e.M.T.b.SOURCE)["ready"]
    with native.court(ready) as (a,clear),e.first.opponent.enabled([]):
        receipts={k:native.replay_point(a,clear,s["point"],"carried")
                  for k,s in zip(("before","after"),target,strict=True)}
    _write(ROOT/"native-reissue.json",dict(id=target[0]["id"],sample=label,receipts=receipts))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("report","reissue"))
    p.add_argument("--core",type=int,default=2)
    import os
    a=p.parse_args();os.sched_setaffinity(0,{a.core})
    if a.mode=="reissue":
        reissue()
    else:
        r=summarize();print(r["learned_second_actions"],r.get("held"),r.get("controls"))
