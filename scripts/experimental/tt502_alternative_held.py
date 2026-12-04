"""Prospective whole held streams for TT502's post-practice fixed alternate component."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt502_joint_choices as study
from . import tt462_streak_match as match
from . import tt462_streak_witness as witness
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


PLAN = study.ROOT / "fixed-alternative-protocol.json"
ROLES = ("original", "other")


def seal():
    if PLAN.exists():
        plan = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in plan["pins"].items()):
            raise ValueError("Post-practice assignment changed")
        return plan
    original = study.seal()
    full = _read(study.ROOT / "allocation.json")
    fit = _read(study.MODEL)
    if fit["advance"] or fit["course"] != _hash(study.COURSE):
        raise ValueError("This is specifically the frozen alternative after the selector failed")
    if list(study.ROOT.glob("held-*")) or list(study.ROOT.glob("stream-*")):
        raise ValueError("The complete first-start panel must still be unopened")
    starts = {r["id"] for r in original["held"]}
    unused = [r["id"] for r in full["assessment"] if r["id"] not in starts]
    if len(unused) != 16 or len(starts) != 8:
        raise ValueError("Expected original reservation with untouched continuation reserve")
    pins = [Path(__file__), study.PLAN, study.COURSE, study.MODEL, Path(study.__file__),
            Path(match.__file__), Path(witness.__file__), study.base.source.G.FEEDS]
    plan = dict(pins={str(p):_hash(p) for p in pins},
        assessment=original["held"], shots=original["shots"], continuation_ids=unused,
        seed=5028214, roles=ROLES,
        method="Choose the fixed other component after practice because it saved 5/12 previously "
        "failed exact cuts and preserved 10/10 paid. The original learned contextual selector failed "
        "and is unchanged. The original eight prospectively allocated TT502 first points remain "
        "unopened. Reserve their other sixteen originally assigned releases for subsequent serves "
        "in the same width class and use the standard TT462 scorer for naturally completed streams. "
        "After an opponent miss or unplayed feed, carry the earned count to the next independently "
        "assigned serve. Service itself contributes nothing; end only on first playable own fault. "
        "Near inference uses the fixed alternative and current public data only, no simulated branch.")
    _write(PLAN,plan)
    return plan


def path(i, role):
    return study.ROOT / f"stream-{i:02d}-{role}.json.gz"


def run_stream(p, i, role):
    f = path(i,role)
    s = _read(f) if f.exists() else dict(plan=_hash(PLAN),role=role,points=[],complete=False,returns=0)
    if s["plan"] != _hash(PLAN) or s["role"] != role:
        raise ValueError("Different frozen competitor")
    count = match.verify_stream(s,p,i)
    court = study.base.source.motor.WORLD[0][0]
    exchange = court.exchange
    while not s["complete"]:
        n = len(s["points"])
        c,shot = match.serve(p,i,n)
        live = match.PointCounter(count)
        def counted(*a,**k):
            out = exchange(*a,**k)
            live.observe(out[-1]["events"])
            return out
        with patch.object(court,"exchange",counted):
            point = study.full(c,shot,role)
        score = live.finish()
        who = witness.update_count(count,witness.native_stats(point["events"]))
        if who["closing"] != score["closing_count"] or who["reason"] != score["reason"]:
            raise ValueError("Independent referee disagrees")
        point.update(point_index=n,shot=shot,actions=point.pop("commands"),**score)
        count = score["closing_count"]
        s["points"].append(point)
        s.update(complete=score["reason"]=="arm_fault",returns=count)
        match.verify_stream(s,p,i)
        _write(f,s)
        print("held",i,role,n,c["id"],count,score["reason"],point["altered"],flush=True)


def compare():
    p = seal()
    rows = []
    for i,c in enumerate(p["assessment"]):
        a,b = (_read(path(i,role)) for role in ROLES)
        if not all(s["complete"] for s in (a,b)):
            raise ValueError("Incomplete native stream")
        role_summary={}
        for mode,s in zip(ROLES,(a,b)):
            match.verify_stream(s,p,i)
            scored = [r for point in s["points"] for r in rally_outcomes(point["events"])]
            role_summary[mode] = dict(returns=s["returns"],powered=sum(r["powered"] for r in scored),
                winners=sum(r["won_on_return"] for r in scored),
                end=[point["reason"] for point in s["points"]],
                point_totals=[len(point["counted_times"]) for point in s["points"]],
                altered=sum(point["altered"] for point in s["points"]))
        common_receipts=[]
        x,y = [z["points"][0] for z in (a,b)]
        for u,v in zip(x["placements"]["delivered"],y["placements"]["delivered"]):
            if arrival(x["events"],u)!=arrival(y["events"],v):
                break
            common_receipts.append(dict(legal=[u["near_landed"],v["near_landed"]],
                touched=[u["near_contact"] is not None,v["near_contact"] is not None]))
        rows.append(dict(index=i,id=c["id"],width=c["exposure"],exact_prefix=common_receipts,
                         roles=role_summary))
    summary = {}
    for mode in ROLES:
        cases = [x["roles"][mode] for x in rows]
        scores = [x["returns"] for x in cases]
        summary[mode] = dict(total=sum(scores),median=median(scores),maximum=max(scores),
            zero=scores.count(0),scores=scores,powered=sum(x["powered"] for x in cases),
            winners=sum(x["winners"] for x in cases))
    _write(study.ROOT/"fixed-alternative-results.json",dict(plan=_hash(PLAN),rows=rows,summary=summary))
    return rows


def play(core):
    p = seal()
    study.base.source.motor.worker([core])
    study.sentinel("before")
    for i in range(len(p["assessment"])):
        for role in ROLES:
            run_stream(p,i,role)
    study.sentinel("after")
    compare()


def prove():
    rows = compare()
    delta = [r["roles"]["other"]["returns"]-r["roles"]["original"]["returns"] for r in rows]
    cases = {delta.index(max(delta)),delta.index(min(delta))}
    p = seal()
    ready = _read(study.base.source.PLAN)["ready"]
    report = []
    with witness.court(ready) as (a,cad):
        for i in sorted(cases):
            out={}
            for role in ROLES:
                s = _read(path(i,role))
                outputs=[]
                for point in s["points"]:
                    with study.base.local.partner.enabled([]):
                        proof = witness.replay_point(a,cad,point,role)
                    if not proof["clearance"]["clear"] or proof["stats"]["near"]!=len(point["counted_times"]):
                        raise ValueError("Witness could not reproduce the score or geometry")
                    outputs.append(proof)
                out[role]=outputs
            report.append(dict(index=i,id=p["assessment"][i]["id"],delta=delta[i],roles=out))
    _write(study.ROOT/"fixed-alternative-native.json",dict(plan=_hash(PLAN),rows=report))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","play","prove"))
    p.add_argument("--core",type=int,default=3)
    a=p.parse_args()
    globals()[a.mode]() if a.mode!="play" else play(a.core)
