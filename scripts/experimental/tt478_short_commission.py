"""Paired native development on the five archived short faults and protected controls."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

from . import tt478_short_footwork as partner, tt469_defensive_reliability as earlier
from . import tt462_streak_match as game, tt462_streak_witness as audit
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT=Path("artifacts/tt478_short_footwork")
PLAN=ROOT/"protocol.json"
TAPE=ROOT/"development.json.gz"
FOCUS=(14802,7435,3599,7041,12825)


def select():
    ROOT.mkdir(exist_ok=True)
    archive={r["id"]:r["roles"]["tt463"] for r in _read(earlier.TAPES)["rows"]}
    p=_read(earlier.PLAN)
    if PLAN.exists():
        plan=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in plan["pins"].items()):
            raise ValueError("Changed archived court, treatment or controls")
        return plan,archive
    def net_earn(r):
        # A genuine protected round-trip in which the near departure met the net.
        phase=False
        hit=False
        for e in r["point"]["events"]:
            if e["kind"]=="legal_return" and e["side"]==-1:
                if phase and hit:return True
                phase=True;hit=False
            elif e["kind"]=="net" and phase and e["ball"][1]<.04:
                hit=True
        return False
    protected=[]
    for width in ("compact","lateral"):
        keep=sorted((c for c in archive.values() if c["exposure"]==width and c["id"] not in FOCUS
                    and c["legal"]>=2 and c["answered"]==c["legal"]),key=lambda c:c["id"])
        short=[c for c in keep if net_earn(c)]
        regular=[c for c in keep if not net_earn(c)]
        protected.extend((c["id"],kind) for c,kind in (
            *((x,"protected_net_route") for x in short[:2]),
            *((x,"protected_ordinary") for x in regular[:2])))
    roster=[dict(id=i,tag="diagnostic_short_fault") for i in FOCUS]+[
        dict(id=i,tag=t) for i,t in protected]
    for c in roster:
        old=archive[c["id"]]["point"]
        c.update(card=old["card"],shot=old["shot"])
        assert c["shot"]==p["shots"][str(c["id"])]
    pins=(Path(__file__),Path(partner.__file__),Path(partner.base.__file__),Path(partner.defense.__file__),
          earlier.PLAN,earlier.TAPES,game.checkpoint("carried"),Path(game.__file__),Path(audit.__file__),
          game.motor.C.core.ATLAS)
    plan=dict(profile=partner.PROFILE,roster=roster,pins={str(f):_hash(f) for f in pins},
              promotion="At least two genuinely new matched powered responses to actual legal arm shots, no loss "
                        "of a matched earlier response or protected ordinary/net route, all new replies "
                        "passing same finite-blade timing/clearance on actual departures. Never use these "
                        "diagnostic and protected cases to estimate population reliability.",
              scope="Reproduce the original TT469 native point versus a single anticipatory footwork version "
                    "on a known weakness-enriched development docket. Initial measured feeds are ineligible.")
    _write(PLAN,plan);return plan,archive


def count(point):
    r=rally_outcomes(point["events"])
    near=sum(x["legal"] for x in r);far=sum(x["powered"] for x in r)
    assert point["closing_count"]==near and point["offers"]==len(r)
    return dict(near=near,answered=far,received=len(r),winning_arm=sum(x["won_on_return"] for x in r))


def match_opportunities(a,b):
    def paid(point):
        events=point["events"]
        near=[(i,v) for i,v in enumerate(events) if v["kind"]=="legal_return" and v["side"]==1][1:]
        due=[(i,v) for i,v in enumerate(rally_outcomes(events)) if v["legal"]]
        return [(n,b,j,h["powered"]) for (n,b),(j,h) in zip(near,due,strict=True)]
    rows=[]
    for j,(x,y) in enumerate(zip(paid(a),paid(b))):
        i,p,leg,first=x;k,q,late,second=y
        n=int(__import__("math").ceil(p["time"]/game.motor.MP.DT-1e-7))
        if p!=q or leg!=late or a["events"][:i+1]!=b["events"][:k+1] or a["actions"][:n]!=b["actions"][:n]:
            break
        rows.append(dict(ordinal=j,delivery_leg=leg+1,near_landing=p,old=first,new=second))
    return rows


def run(core):
    plan,source=select()
    game.motor.worker([core])
    x=_read(TAPE) if TAPE.exists() else dict(plan=_hash(PLAN),rows=[])
    assert x["plan"]==_hash(PLAN)
    assert [r["id"] for r in x["rows"]]==[q["id"] for q in plan["roster"][:len(x["rows"])]]
    for c in plan["roster"][len(x["rows"]):]:
        i=c["id"];log=[];start=process_time()
        original=source[i]["point"]
        with partner.enabled(log):
            alternative=game.play_one(game.motor.WORLD[0],c["card"],c["shot"],"carried",0)
        p=match_opportunities(original,alternative)
        physical=game.motor.WORLD[0][0].partner
        x["rows"].append(dict(id=i,tag=c["tag"],old=count(original),new=count(alternative),
                              matched=p,new_point=alternative,interventions=log,
                              unchanged=all(digest_json(alternative[k])==digest_json(original[k]) for k in
                                            ("actions","events","placements")),
                              maximum_speed=physical.max_speed,maximum_force=physical.max_force,
                              cpu_s=process_time()-start))
        _write(TAPE,x)
        print("TT478",i,x["rows"][-1]["old"],x["rows"][-1]["new"],"new exact",
              sum(q["new"] and not q["old"] for q in p),
              [(a["mode"],a.get("accepted")) for a in log if a["mode"].startswith(("footwork","attained"))],
              flush=True)


def confirm(core):
    plan,source=select();t=_read(TAPE)
    assert t["plan"]==_hash(PLAN) and [r["id"] for r in t["rows"]]==[r["id"] for r in plan["roster"]]
    status=dict(plan=_hash(PLAN),tape=_hash(TAPE),verified=[],rescue_ids=[],lost_matched=[],
                protected=[],native_clear=True)
    ready=_read(game.motor.T.b.SOURCE)["ready"]
    with audit.court(ready) as (a,clear):
        for r in t["rows"]:
            current=r["new_point"];old=source[r["id"]]["point"]
            gains=[x for x in r["matched"] if x["new"] and not x["old"]]
            losses=[x for x in r["matched"] if x["old"] and not x["new"]]
            if losses:status["lost_matched"].append(r["id"])
            if r["tag"].startswith("protected"):
                status["protected"].append(dict(id=r["id"],exact=r["unchanged"],before=r["old"],after=r["new"]))
            if not gains and r["unchanged"] and r["id"] not in (plan["roster"][-1]["id"],):
                continue
            with partner.enabled([]):z=audit.replay_point(a,clear,current,"carried")
            certs=[]
            for q in gains:
                leg=q["delivery_leg"]
                o=next(x for x in current["placements"]["delivered"] if x["leg"]==leg)
                hit=o["far_contact"]
                sep=next(x for x in current["events"] if x.get("collider")=="rival_racket"
                         and x["kind"]=="separation" and hit["time"]<=x["time"]<=o["near_bounce"]["time"])
                p=a.partner
                flight=p.flight.outgoing(*(sep[k] for k in ("ball","velocity","spin")),-1.86)
                cert=p.atlas.screen(flight,timing=True)
                certs.append(dict(leg=leg,incoming=q["near_landing"],far_contact=hit,first_bounce=o["near_bounce"],
                                  far_separation=sep,timed_stock_patch=cert))
            status["verified"].append(dict(id=r["id"],replay=z,new_verified_arrivals=certs))
            status["native_clear"]&=z["clearance"]["clear"]
            if certs and all(q["timed_stock_patch"] is not None for q in certs) and z["clearance"]["clear"]:
                status["rescue_ids"].append(r["id"])
        status["eligible_fresh_confirmation"]=bool(len(status["rescue_ids"])>=2 and not status["lost_matched"]
            and status["native_clear"] and all(r["exact"] or r["after"]["answered"]>=r["before"]["answered"]
                                               for r in status["protected"]))
    _write(ROOT/"results.json",status)
    print("TT478 decision",status["eligible_fresh_confirmation"],status["rescue_ids"],status["lost_matched"],flush=True)


if __name__=="__main__":
    import os
    q=ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run","confirm"));q.add_argument("--core",type=int,default=2)
    a=q.parse_args();os.sched_setaffinity(0,{a.core})
    if a.mode=="seal":select()
    elif a.mode=="run":run(a.core)
    else:confirm(a.core)
