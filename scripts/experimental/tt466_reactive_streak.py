"""Measure real direct-arm streaks with a separately qualified physical opponent."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import tt462_streak_match as match, tt462_streak_witness as native
from . import tt463_reactive_repair as opponent
from . import tt457_far_net_recovery as net
from . import tt464_opponent_reliability as qualify
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt466_reactive_streak")
PLAN = ROOT/"protocol.json"
GATE = ROOT/"qualification.json"
SEED, STARTS = 4661203, 12
WIDTHS = ("compact","lateral")
AXES = ("lateral_m","depth_m","speed_at_bounce_m_s")
MIN_RATE, MIN_RETURNS, MIN_SPAN_FRACTION = .99, 400, .80
SCHEMA = "tt466-tt462-direct-arm-stronger-opponent-v1"


def law_paths(candidate):
    m = match.motor
    paths = [Path(m.C.core.__file__),Path(m.T.b.__file__)]
    if candidate:
        paths.extend((Path(opponent.__file__),Path(net.__file__)))
    return paths


def law_identity(candidate):
    # Exactly the TT464 law identity. There are no learner/command changes.
    return digest_json({str(f):_hash(f) for f in law_paths(candidate)})


def fixed_paths():
    m = match.motor
    return (match.checkpoint("carried"),m.G.FEEDS,m.T.b.SOURCE,m.G.COURSE.OPTIC,
            m.T.b.BASE,m.continued.ENTRY,m.T.PLAN,m.T.BANK,m.T.path("practice","cold"),m.FIELD,m.ACTUAL,
            Path(match.__file__),Path(native.__file__),Path(match.carried.__file__),
            Path(m.__file__),Path(m.T.__file__),Path(m.continued.__file__),*law_paths(True))


def seal():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    pool,raw = match.measured()
    m = match.motor
    _,_,seeds,used,limits,_ = pool.reference.candidate_pool()
    manifests = set(m.G.manifests(before=466))
    for folder in ROOT.parent.glob("tt4[3456][0-9]_*"):
        if folder==ROOT:
            continue
        for glob in ("*plan.json","*starts.json","**/protocol.json","streak-*.json.gz","witness.json.gz"):
            manifests.update(folder.glob(glob))
    for f in sorted(manifests):
        for v in m.G.fresh.records(_read(f)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):
                used.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fingerprint(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    previous={fingerprint(i) for i in used if i in raw}
    picks = []
    rng=np.random.default_rng(SEED)
    candidates=sorted(pool.eligible(raw,used,limits));rng.shuffle(candidates)
    for i in candidates:
        fp=fingerprint(i)
        if fp in previous:
            continue
        previous.add(fp);picks.append(i)
    if len(picks)<STARTS+24:
        raise ValueError("Insufficient unseen measured serve trajectories")
    def new_seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(s)
        return s
    cards=[dict(pool.card(i,"full",j,new_seed()),index=j,opening="random",profile="reach",
                exposure=WIDTHS[j%2],reply_seed=new_seed()) for j,i in enumerate(picks[:STARTS])]
    p=dict(schema=SCHEMA, seed=SEED, assessment=cards, shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
           continuation_ids=sorted(picks[STARTS:]), historical_seed_exclusions=sorted(seeds),
           checkpoints=dict(carried=_hash(match.checkpoint("carried"))),feeds_sha256=_hash(m.G.FEEDS),
           pins={str(f):_hash(Path(f)) for f in fixed_paths()},
           rules="Identical TT462 counters and measured serve selection. Legal near landings after a native far delivery "
                 "score once. Carry across opponent-lost points, replay unplayed services and lets at zero new credit, "
                 "finish only at a lost playable point. No learner policy changes or post-release replacements.",
           qualification=dict(rate=MIN_RATE,minimum_legal=MIN_RETURNS,min_candidate_stock_span=MIN_SPAN_FRACTION,
                              axes=AXES,mandatory_widths=WIDTHS))
    _write(PLAN,p)
    return p


def gate_metrics(stock,candidate):
    """An official assessment requires both reliability and maintained measured diversity."""
    a=candidate["all"]
    s,c=(r["flight"]["actual_reply_quantiles_10_50_90"] for r in (stock,candidate))
    intervals={}
    for axis in AXES:
        if axis not in s or axis not in c:
            intervals[axis]=None
            continue
        base=s[axis][-1]-s[axis][0]; trial=c[axis][-1]-c[axis][0]
        intervals[axis]=dict(stock=base,candidate=trial,fraction=trial/base if base>0 else None)
    widths={w:candidate["widths"][w]["answered"] for w in WIDTHS}
    reliable=a["legal"]>=MIN_RETURNS and a["answered"]>=MIN_RATE*a["legal"]
    varied=all(v is not None and v["fraction"] is not None and v["fraction"]>=MIN_SPAN_FRACTION
               for v in intervals.values()) and all(widths.values())
    return dict(passed=bool(reliable and varied),volume_and_rate=bool(reliable),shot_variation=bool(varied),
                candidate_rate=a,stock_rate=stock["all"],actual_reply_span_10_90=intervals,
                candidate_actual_answers_by_width=widths)


def check_qualification(root=qualify.ROOT):
    """Certify saved TT464 games; don't re-run a single TT464 point or use TT466 outcomes."""
    names=("stock","candidate")
    f={role:root/f"{role}.json" for role in names}
    if not all(p.exists() for p in f.values()):
        return dict(status="pending",reason="TT464 has not reported both full primary arms")
    profiles={role:_read(f[role]) for role in names}
    dirs=[root]
    if any(doc["all"]["legal"]<MIN_RETURNS for doc in profiles.values()):
        f={role:root/f"{role}-combined.json" for role in names}
        if not all(p.exists() for p in f.values()):
            return dict(status="pending",reason="The sealed TT464 reserve has not reported both arms")
        profiles={role:_read(f[role]) for role in names}
        dirs.append(root/"reserve")
    qplan={}
    compiled={}
    for role in names:
        identity=law_identity(role=="candidate")
        ledger=[]
        for d in dirs:
            path=d/"protocol.json";plan=_read(path)
            qplan[str(path)]=_hash(path)
            if plan["checkpoint"]!=_hash(match.checkpoint("carried")) or plan["feeds"]!=_hash(match.motor.G.FEEDS):
                raise ValueError("TT464 did not measure the frozen TT466 arm and native launch catalog")
            if d!=root and plan["primary_sha256"]!=_hash(root/"protocol.json"):
                raise ValueError("TT464 reserve does not belong to the primary course")
            for card in plan["assessment"]:
                row=_read(d/role/f"{card['index']:03d}.json.gz")
                point=row["point"]
                if (row["plan_sha256"]!=qplan[str(path)] or row["opponent_sha256"]!=identity
                    or row["id"]!=card["id"] or row["exposure"]!=card["exposure"] or point["card"]!=card
                    or point["shot"]!=plan["shots"][str(card["id"])]):
                    raise ValueError("TT464 saved point belongs to a different measured card or opponent")
                score=native.native_stats(point["events"])
                if (row["legal"],row["answered"],row["no_feed"])!=(score["near"],score["answered"],not score["far"]):
                    raise ValueError("Independent legal return recount differs from TT464 receipt")
                if len(point["placements"]["delivered"])!=score["far"]:
                    raise ValueError("TT464 placement count disagrees with native far scoring")
                ledger.append(row)
        if len(ledger)!=len(set(r["id"] for r in ledger)):
            raise ValueError("TT464 reused a primary/reserve start")
        doc=profiles[role]
        groups=[(doc["all"],ledger)]+[(doc["widths"][w],[r for r in ledger if r["exposure"]==w]) for w in WIDTHS]
        for reported,group in groups:
            legal=sum(r["legal"] for r in group)
            answered=sum(r["answered"] for r in group)
            expected=(len(group),legal,answered,sum(r["no_feed"] for r in group),answered/legal if legal else None)
            if tuple(reported[k] for k in ("games","legal","answered","no_feeds","rate"))!=expected:
                raise ValueError("TT464 published answer rate doesn't match the complete tapes")
        if qualify.flight_report(ledger)!=doc["flight"]:
            raise ValueError("TT464 published return rate/variation doesn't match complete tapes")
        compiled[role]=[dict(id=r["id"],events=digest_json(r["point"]["events"])) for r in ledger]
    verdict=gate_metrics(profiles["stock"],profiles["candidate"])
    return dict(status="qualified" if verdict["passed"] else "failed",**verdict,
                gate=dict(required_rate=MIN_RATE,required_legal=MIN_RETURNS,variation_floor=MIN_SPAN_FRACTION),
                measured_plans=qplan, measured_summary_sha256={str(path):_hash(path) for path in f.values()},
                native_event_ledger_sha256={role:digest_json(v) for role,v in compiled.items()},
                checkpoint_sha256=_hash(match.checkpoint("carried")),opponent_sha256=law_identity(True))


def verify_plan(p,receipt):
    if set(p["pins"])!={str(f) for f in fixed_paths()} or any(_hash(Path(f))!=h for f,h in p["pins"].items()):
        raise ValueError("Sealed learner, physics hookup or observations changed")
    if receipt["status"]!="qualified" or not receipt["passed"]:
        raise ValueError("Official TT466 play is forbidden until TT464 passes")
    if (receipt["checkpoint_sha256"]!=p["checkpoints"]["carried"] or receipt["opponent_sha256"]!=law_identity(True)
        or any(_hash(Path(f))!=h for f,h in (receipt["measured_plans"]|receipt["measured_summary_sha256"]).items())):
        raise ValueError("Different qualification course, opponent or checkpoint")


def stream_path(i):
    return ROOT/f"streak-{i:02d}.json.gz"


def run_stream(plan,i,receipt):
    file=stream_path(i)
    pins=dict(schema=SCHEMA,role="carried",stream=i,plan_sha256=_hash(PLAN),
              checkpoint_sha256=plan["checkpoints"]["carried"],qualification_sha256=_hash(GATE),
              opponent_sha256=receipt["opponent_sha256"])
    data=_read(file) if file.exists() else dict(**pins,points=[],complete=False)
    if any(data[k]!=v for k,v in pins.items()):
        raise ValueError("Changed TT466 streak on resume")
    count=match.verify_stream(data,plan,i)
    if data["complete"]:
        return
    log=[]
    # Surround the physical receiver only; the ordinary table-side actor and
    # its observation/action loop are exactly TT462's unmodified implementation.
    with opponent.enabled(log):
        while not data["complete"]:
            j=len(data["points"]);c,s=match.serve(plan,i,j);n=len(log)
            r=match.play_one(match.motor.WORLD[0],c,s,"carried",count)
            count=r["closing_count"]
            data["points"].append(dict(point_index=j,opponent_recoveries=log[n:],**r))
            data.update(complete=r["reason"]=="arm_fault",returns=count)
            _write(file,data)
            print("TT466",i,j,c["id"],r["opening_count"],count,r["reason"],flush=True)


def assess(plan,receipt,core):
    verify_plan(plan,receipt)
    match.motor.worker([core])
    for i in range(len(plan["assessment"])):
        run_stream(plan,i,receipt)


def audit(plan,receipt):
    verify_plan(plan,receipt)
    rows=[];used=set();historical=set(plan["historical_seed_exclusions"])
    for i in range(len(plan["assessment"])):
        file=stream_path(i);data=_read(file)
        if (not data["complete"] or data["qualification_sha256"]!=_hash(GATE)
            or data["opponent_sha256"]!=law_identity(True)):
            raise ValueError("Unfinished or wrong-law streak")
        for j,point in enumerate(data["points"]):
            c=point["card"]
            seed_pair=(c["seed"],c["reply_seed"])
            started_historically=j>0 and any(z in historical for z in seed_pair)
            if len(set(seed_pair))!=2 or any(z in used for z in seed_pair) or started_historically:
                raise ValueError("Streaks were not drawn under distinct far random streams")
            used.update(seed_pair)
        with opponent.enabled([]):
            proof=native.replay_stream(file,ROOT/f"native-streak-{i:02d}.json",PLAN)
        pts=proof["points"]
        near=[p["stats"]["near"] for p in pts]
        best=int(np.argmax(near))
        rows.append(dict(stream=i,id=pts[0]["id"],exposure=plan["assessment"][i]["exposure"],
                         streak=proof["returns"],certified=proof["certified"],per_point=near,
                         longest_ordinary_point=dict(index=best,serve_id=pts[best]["id"],near=near[best],
                             far=pts[best]["stats"]["far"],native_seconds=pts[best]["simulated_s"],
                             terminal=pts[best]["stats"]["official_terminal"]),
                         points=len(pts),endings=proof["ending_counts"],actual_far_deliveries=proof["actual_far_deliveries"],
                         answered=sum(p["stats"]["answered"] for p in pts),
                         official_first_deliveries=sum(p["stats"]["opening_delivered"] for p in pts),
                         penetration_samples=sum(p["clearance"]["penetration_samples"] for p in pts)))
    v=[r["streak"] for r in rows];largest=max(r["longest_ordinary_point"]["near"] for r in rows)
    endings=Counter()
    for r in rows:
        endings.update(r["endings"])
    total=sum(v);answers=sum(r["answered"] for r in rows)
    _write(ROOT/"results.json",dict(schema=SCHEMA,qualification_sha256=_hash(GATE),plan_sha256=_hash(PLAN),
           outcome="certified" if all(r["certified"] for r in rows) else "scored_not_all_clear",
           qualified_gate=True,rows=rows,median_streak=median(v),p10_median_p90=np.quantile(v,[.1,.5,.9]).tolist(),
           max_streak=max(v),max_ordinary_point=largest,zero=v.count(0),total_counted_arm_returns=total,
           counts_at_least={str(k):sum(x>=k for x in v) for k in (5,10,20,100)},endings=dict(endings),
           near_legal_landed=total,opponent_answered=answers,opponent_answer_rate=answers/total if total else None,
           actual_far_deliveries=sum(r["actual_far_deliveries"] for r in rows),
           total_points=sum(r["points"] for r in rows),checkpoint_sha256=plan["checkpoints"]["carried"],
           opponent_sha256=receipt["opponent_sha256"]))


def main():
    import os
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","gate","assess","audit","all"))
    p.add_argument("--core",type=int,default=2)
    a=p.parse_args();os.sched_setaffinity(0,{a.core})
    plan=seal()
    if a.stage=="seal":
        return
    receipt=check_qualification()
    # For an already-run panel the gate receipt is frozen, even if archiving
    # later presents the same data under a different independent proof revision.
    if any(ROOT.glob("streak-*.json.gz")):
        if receipt!=_read(GATE):
            raise ValueError("Qualification changed after the official panel started")
    else:
        _write(GATE,receipt)
    print("TT466 qualification",receipt["status"],flush=True)
    if a.stage=="gate" or receipt["status"]!="qualified":
        return
    if a.stage in ("all","assess"):
        assess(plan,receipt,a.core)
    if a.stage in ("all","audit"):
        audit(plan,receipt)


if __name__=="__main__":
    main()
