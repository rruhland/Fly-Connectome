"""Recount sealed qualification and audit actual staged arrivals under the immutable law."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import tt478_short_qualification as q, tt478_short_footwork as partner
from . import tt478_short_verify as support, tt462_streak_witness as native
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def select_qualification():
    p=q.enroll();snap=_read(q.TAPE);r=_read(q.ROOT/"qualification-results.json")
    rows=snap["rows"]
    if (snap["plan_sha256"]!=_hash(q.PLAN) or r["tape_sha256"]!=_hash(q.TAPE)
        or [z["point"]["card"] for z in rows]!=p["assessment"][:len(rows)]):
        raise ValueError("Qualification does not contain the complete sealed leading blocks")
    if len(rows)!=sum(p["blocks"][:snap["completed_blocks"]]):
        raise ValueError("An incomplete block cannot qualify")
    return p,rows,r


def audited():
    p,rows,result=select_qualification()
    official=Counter();height=[]
    for r in rows:
        point=r["point"]
        score=native.native_stats(point["events"])
        if (score["near"],score["answered"],score["far"])!=(r["legal"],r["answered"],len(point["placements"]["delivered"])):
            raise ValueError("Independent native legal counts disagree with qualification")
        native.verify_draws(point["card"],point["placements"])
        if r["max_far_speed"]>partner.P.LINEAR_SPEED+.04 or r["max_far_force"]>partner.P.MASS*partner.P.LINEAR_ACCELERATION+.04:
            raise ValueError("Measured far motion exceeds the native envelope")
        official.update(near_legal=score["near"],answered=score["answered"],far_deliveries=score["far"])
    if official["near_legal"]!=result["candidate"]["legal"] or official["answered"]!=result["candidate"]["answered"]:
        raise ValueError("Report diverges from independently recounted native point events")
    ready=_read(q.match.motor.T.b.SOURCE)["ready"]
    staged=[]
    samples={}
    with native.court(ready) as (arena,clearance):
        for r in rows:
            pp=r["point"]; ds={v["leg"]:v for v in pp["placements"]["delivered"]}
            if not r["footwork"] and r["legal"] and r["exposure"] not in samples:
                samples[r["exposure"]]=r
            for start in r["footwork"]:
                if start["mode"]!="footwork_start":continue
                i=start["leg"];actual=ds.get(i)
                if actual is None:
                    staged.append(dict(id=r["id"],leg=i,delivered=False))
                    continue
                prev=next(e for e in reversed(pp["events"]) if e["kind"]=="legal_return" and e["side"]==1
                          and e["time"]<=actual["far_contact"]["time"])
                receipt=support.actual_patch(arena,pp,dict(delivery_leg=i,near_landing=prev))
                staged.append(dict(id=r["id"],leg=i,delivered=True,proof=receipt))
                if "actual_footwork" not in samples:
                    samples["actual_footwork"]=r
        actual=[]
        for name,r in samples.items():
            with partner.enabled([]):
                proof=native.replay_point(arena,clearance,r["point"],"tt478")
            actual.append(dict(kind=name,id=r["id"],proof=proof))
    out=dict(plan_sha256=_hash(q.PLAN),tape_sha256=_hash(q.TAPE),independent_native_counts=dict(official),
             checked_actual_footwork=staged,commands_only_replays=actual,
             all_staged_deliveries_certified=all(not x["delivered"] or x["proof"]["stock_reach"] for x in staged),
             all_replayed_cad_clear=all(x["proof"]["clearance"]["clear"] for x in actual))
    _write(q.ROOT/"qualification-native-audit.json",out);return out


def rich():
    root=Path("artifacts/tt476_teacher_capacity")
    plan=_read(root/"protocol.json")
    card=next(c for c in plan["assessment"] if c["id"]==11820)
    f=root/"teacher"/f"{card['index']:03d}.json.gz"
    r=_read(f)
    point=dict(r["record"],card=card)
    if r["plan"]!=_hash(root/"protocol.json") or point["placements"]["card"]!=card:
        raise ValueError("The recorded teacher point changed")
    trace=[]
    with native.court(plan["ready"]) as (arena,clearance),partner.enabled(trace):
        result=native.replay_point(arena,clearance,point,"archived near teacher under TT478")
    _write(q.ROOT/"rich-teacher-11820-native.json",dict(source=str(f),source_sha256=_hash(f),proof=result,
                                                true_far_responses=result["stats"]["answered"],
                                                footwork=[r for r in trace if r["mode"]=="footwork_start"],
                                                caution="Fixed signed near actions, no retuning; not a new independent point."))
    return result


if __name__=="__main__":
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("qualify","rich"));p.add_argument("--core",type=int,default=3)
    a=p.parse_args();os.sched_setaffinity(0,{a.core})
    (audited if a.mode=="qualify" else rich)()
