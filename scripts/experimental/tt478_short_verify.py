"""Independently verify exact TT478 earned inputs, native replay, reach and clearance."""
from argparse import ArgumentParser
from math import ceil

from . import tt478_short_commission as trial, tt478_short_footwork as family
from . import tt462_streak_witness as native
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def paid(point):
    e=point["events"]
    awards=[(j,v) for j,v in enumerate(e) if v["kind"]=="legal_return" and v["side"]==1][1:]
    outcomes=[(j,v) for j,v in enumerate(rally_outcomes(e)) if v["legal"]]
    return [(n,k,v,z["powered"]) for (n,v),(k,z) in zip(awards,outcomes,strict=True)]


def shared(a,b):
    """Canonical native prefixes are exact, regardless of JSON tuple representation."""
    out=[]
    for j,(l,r) in enumerate(zip(paid(a),paid(b))):
        i,leg,u,x=l
        k,m,v,y=r
        n=int(ceil(u["time"]/trial.game.motor.MP.DT-1e-7))
        if (leg!=m or digest_json(a["events"][:i+1])!=digest_json(b["events"][:k+1])
            or digest_json(a["actions"][:n])!=digest_json(b["actions"][:n])):
            break
        out.append(dict(ordinal=j,delivery_leg=leg+1,near_landing=u,old=x,new=y,identical_control_clocks=n))
    return out


def actual_patch(arena,point,g):
    leg=g["delivery_leg"]
    o=next(x for x in point["placements"]["delivered"] if x["leg"]==leg)
    hit=o["far_contact"]
    sep=next(x for x in point["events"] if x.get("collider")=="rival_racket" and x["kind"]=="separation"
             and hit["time"]<=x["time"]<=o["near_bounce"]["time"])
    p=arena.partner
    path=p.flight.outgoing(*(sep[k] for k in ("ball","velocity","spin")),-1.86)
    cert=p.atlas.screen(path,timing=True)
    return dict(leg=leg,matched_arm_landing=g["near_landing"],actual_far_strike=hit,
                actual_far_separation=sep,actual_near_bounce=o["near_bounce"],
                stock_reach=cert)


def run():
    plan,source=trial.select()
    t=_read(trial.TAPE)
    assert t["plan"]==_hash(trial.PLAN) and [r["id"] for r in t["rows"]]==[q["id"] for q in plan["roster"]]
    rows=[]
    for r in t["rows"]:
        x=r["new_point"];old=source[r["id"]]["point"]
        proof=shared(old,x)
        gain=[q for q in proof if q["new"] and not q["old"]]
        loss=[q for q in proof if q["old"] and not q["new"]]
        # Pin the immutable original request lottery on every shared earlier leg.
        for a,b in zip(old["placements"]["requested"],x["placements"]["requested"]):
            assert a["target"]==b["target"]
        rows.append(dict(id=r["id"],tag=r["tag"],matched=proof,gains=gain,losses=loss,old=r["old"],new=r["new"],
                         unchanged=r["unchanged"],achieved_far_speed_mps=r["maximum_speed"],
                         achieved_far_force_n=r["maximum_force"]))
    _write(trial.ROOT/"matched-ledger.json",dict(plan=_hash(trial.PLAN),tape=_hash(trial.TAPE),rows=rows))
    out=trial.ROOT/"verification.json"
    frozen=dict(plan=_hash(trial.PLAN),tape=_hash(trial.TAPE))
    statement=_read(out) if out.exists() else dict(**frozen,checks=[])
    assert all(statement[k]==v for k,v in frozen.items())
    ready=_read(trial.game.motor.T.b.SOURCE)["ready"]
    wanted=[r for r in rows if r["gains"] or not r["unchanged"] or r["id"]==rows[-1]["id"]]
    assert [q["id"] for q in statement["checks"]]==[r["id"] for r in wanted[:len(statement["checks"])]]
    with native.court(ready) as (a,clear):
        for r in wanted[len(statement["checks"]):]:
            i=r["id"]
            cur=next(q["new_point"] for q in t["rows"] if q["id"]==i)
            with family.enabled([]):
                new=native.replay_point(a,clear,cur,"tt478")
            verified=[actual_patch(a,cur,g) for g in r["gains"]]
            if r["gains"]:
                with family.base.enabled([]):
                    before=native.replay_point(a,clear,source[i]["point"],"tt463")
            else:
                before=None
            statement["checks"].append(dict(id=i,new=new,old=before,verified_new_receipts=verified))
            _write(out,statement)
            print("TT478 native",i,new["clearance"]["clear"],
                  [bool(q["stock_reach"]) for q in verified],flush=True)
    warranted=[c["id"] for c in statement["checks"] if c["verified_new_receipts"]
               and c["new"]["clearance"]["clear"] and c["old"]["clearance"]["clear"]
               and all(p["stock_reach"] for p in c["verified_new_receipts"])]
    protected=[r for r in rows if r["tag"].startswith("protected")]
    statement.update(rescue_ids=warranted,lost_matched=[r["id"] for r in rows if r["losses"]],
                     protected_unchanged=sum(r["unchanged"] for r in protected),
                     protected_assigned=len(protected),
                     all_cad_clear=all(c["new"]["clearance"]["clear"] and
                                      (c["old"] is None or c["old"]["clearance"]["clear"]) for c in statement["checks"]))
    statement["official_cohort_warranted"]=bool(len(warranted)>=2 and not statement["lost_matched"]
         and statement["all_cad_clear"] and statement["protected_unchanged"]==len(protected)
         and all(r["achieved_far_speed_mps"]<=family.P.LINEAR_SPEED+.035 and
                 r["achieved_far_force_n"]<=family.P.MASS*family.P.LINEAR_ACCELERATION+.035 for r in rows))
    _write(out,statement)
    print("TT478 pass",statement["official_cohort_warranted"],warranted,flush=True)


if __name__=="__main__":
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("--core",type=int,default=3)
    a=p.parse_args();os.sched_setaffinity(0,{a.core});run()
