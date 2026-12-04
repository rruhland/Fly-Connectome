"""Independent candidate-only physical qualification of TT478 on full native points."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import tt478_short_footwork as partner, tt478_short_commission as course
from . import tt478_short_verify as verify, tt469_defensive_reliability as historical
from . import tt464_opponent_reliability as stats, tt462_streak_match as match
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = course.ROOT
PLAN = ROOT/"qualification-plan.json"
RUNDIR = ROOT/"qualification-runs"
TAPE = ROOT/"qualification-complete.json.gz"
SEED = 4781203
BLOCKS = (240,120,120)
MINIMUM = 400
THRESHOLD = .99
WIDTHS = ("compact","lateral")
SPANS = ("lateral_m","depth_m","speed_at_bounce_m_s")


def enroll():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):
            raise ValueError("Frozen qualifying court, opponent or input changed")
        return p
    d=_read(ROOT/"verification.json")
    if not d["official_cohort_warranted"] or d["tape"]!=_hash(course.TAPE):
        raise ValueError("The independent development guard must pass before enrollment")
    m=match.motor;pool,raw=match.measured()
    _,_,seeds,used,limits,_=pool.reference.candidate_pool()
    manifests=set(m.G.manifests(before=478))
    for folder in ROOT.parent.glob("tt4[34567][0-9]_*"):
        for glob in ("*plan.json","*starts.json","**/protocol.json","streak-*.json.gz","witness.json.gz"):
            manifests.update(folder.glob(glob))
    for f in sorted(manifests):
        if f==PLAN:continue
        for z in m.G.fresh.records(_read(f)):
            i=z.get("id",z.get("release"))
            if isinstance(i,int):used.add(i)
            seeds.update(z[k] for k in ("seed","reply_seed") if isinstance(z.get(k),int))
    def fingerprint(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    denied={fingerprint(i) for i in used if i in raw}
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    rng=np.random.default_rng(SEED)
    ids=sorted(pool.eligible(raw,used,limits));rng.shuffle(ids)
    assessment=[]
    for i in ids:
        fp=fingerprint(i)
        if fp in denied:continue
        denied.add(fp);j=len(assessment)
        assessment.append(dict(pool.card(i,"full",j,seed()),index=j,opening="random",profile="reach",
                               exposure=WIDTHS[j%2],reply_seed=seed()))
        if len(assessment)==sum(BLOCKS):break
    if len(assessment)!=sum(BLOCKS):
        raise ValueError("Insufficient fresh measured points")
    previous=_read(historical.PLAN)
    assert not {x["id"] for x in assessment} & {x["id"] for x in previous["assessment"]}
    pins=(Path(__file__),Path(partner.__file__),Path(partner.base.__file__),Path(partner.defense.__file__),
          Path(match.__file__),Path(verify.__file__),Path(m.__file__),m.C.core.ATLAS,m.G.FEEDS,
          match.checkpoint("carried"),m.T.b.BASE,m.continued.ENTRY,m.FIELD,m.ACTUAL,m.G.COURSE.OPTIC,
          ROOT/"verification.json",historical.ROOT/"results.json")
    p=dict(schema="tt478-independent-conditional-reliability-v1",candidate=partner.PROFILE,seed=SEED,
           pins={str(f):_hash(f) for f in pins}, assessment=assessment,
           shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in assessment},
           blocks=BLOCKS,eligible_shots_minimum=MINIMUM,observed_rate_threshold=THRESHOLD,
           method="One independent prospective candidate-only assessment with the identical frozen TT458 near arm "
                  "and fixed standard compact/lateral widths in equal numbers. Measure every complete native point. "
                  "Only open another entire sealed balanced block when fewer than 400 actual legal arm shots have "
                  "been earned so far. No result- or rate-dependent stopping. Near arm wins, no-feeds and legal "
                  "initial feeds which the opponent did not answer are retained separately. No new paired causal "
                  "claim from the historical TT469 aggregate; it is descriptive only. All published replies to "
                  "earned arm strokes arise from real far contact and a legal near landing.",
           openness="Actual lateral, depth and speed central-80% spans against pinned wider TT469 historical "
                    "TT463, with minimum 80% per span and actual replies in both styles. A qualifying observed "
                    "rate is not a claim that the confidence interval is wholly above 99%.",
           source_arm_sha256=_hash(match.checkpoint("carried")))
    _write(PLAN,p);return p


def one(c,s):
    f=RUNDIR/f"{c['index']:03d}.json.gz"
    if f.exists():return get(c)
    log=[];start=process_time()
    with partner.enabled(log):
        point=match.play_one(match.motor.WORLD[0],c,s,"carried",0)
    q=rally_outcomes(point["events"]);a=match.motor.WORLD[0][0]
    legal=sum(k["legal"] for k in q);answered=sum(k["powered"] for k in q)
    if (len(point["placements"]["delivered"])!=len(q) or point["offers"]!=len(q) or point["closing_count"]!=legal
            or sum(k["won_on_return"] for k in q)!=legal-answered):
        raise ValueError("Official answer or winning-shot ledger mismatched")
    x=dict(id=c["id"],exposure=c["exposure"],legal=legal,answered=answered,no_feed=not q,
           point=point,footwork=[r for r in log if r["mode"] in ("footwork_start","attained_short_replan")],
           initial_feed=any(e["kind"]=="legal_return" and e["side"]==1 for e in point["events"]),
           max_far_speed=a.partner.max_speed,max_far_force=a.partner.max_force,
           cpu_s=process_time()-start,plan_sha256=_hash(PLAN))
    _write(f,x);return x


def get(c):
    r=_read(RUNDIR/f"{c['index']:03d}.json.gz")
    if r["plan_sha256"]!=_hash(PLAN) or r["point"]["card"]!=c:
        raise ValueError("A saved point belongs to a different card")
    return r


def performance(p,rows,n):
    total=stats.stats(rows)
    widths={mode:stats.stats([r for r in rows if r["exposure"]==mode]) for mode in WIDTHS}
    flight=stats.flight_report(rows)
    history=_read(historical.ROOT/"results.json")["roles"]["tt463"]
    q=flight["actual_reply_quantiles_10_50_90"]
    old=history["flight"]["actual_reply_quantiles_10_50_90"]
    span={k:(q[k][-1]-q[k][0])/(old[k][-1]-old[k][0]) for k in SPANS} if q else {}
    staged=Counter()
    for r in rows:
        deliveries={z["leg"] for z in r["point"]["placements"]["delivered"]}
        staged.update(a["mode"] for a in r["footwork"])
        staged["staged_deliveries"]+=sum(a["leg"] in deliveries for a in r["footwork"] if a["mode"]=="footwork_start")
    remaining=[]
    for r in rows:
        if r["legal"]==r["answered"]:continue
        remains=[x for x in r["point"]["events"] if x["kind"]=="legal_return" and x["side"]==1][1:]
        labels=[q for q in rally_outcomes(r["point"]["events"]) if q["legal"]]
        remaining.extend(dict(id=r["id"],terminal=r["point"]["terminal"],legal_bounce=e)
                         for e,w in zip(remains,labels,strict=True) if not w["powered"])
    strength=total["legal"]>=MINIMUM and total["rate"]>=THRESHOLD
    variation=bool(span and all(v>=.8 for v in span.values()) and all(r["answered"] for r in widths.values()))
    out=dict(plan_sha256=_hash(PLAN),tape_sha256=_hash(TAPE),completed_blocks=n,
             candidate=total,widths=widths,flight=flight,historical_tt463=history["all"],variation_span_fraction=span,
             enough_and_observed_rate=bool(strength),variation_retained=variation,first_feed_losses=sum(r["no_feed"] and r["initial_feed"] for r in rows),
             no_initial_feed=sum(not r["initial_feed"] for r in rows),footwork=dict(staged),misses=remaining,
             comparative_scope=p["method"],physical_cpu_s=sum(r["cpu_s"] for r in rows))
    _write(ROOT/"qualification-results.json",out);return out


def run(core):
    p=enroll();RUNDIR.mkdir(exist_ok=True)
    match.motor.worker([core])
    rows=[];offset=0
    for n,block in enumerate(p["blocks"],1):
        for c in p["assessment"][offset:offset+block]:
            r=one(c,p["shots"][str(c["id"])])
            rows.append(r)
            if len(rows)%20==0:
                print("TT478 independent",len(rows),"points sealed",flush=True)
        offset+=block
        if sum(r["legal"] for r in rows)>=MINIMUM:
            break
    _write(TAPE,dict(plan_sha256=_hash(PLAN),completed_blocks=n,rows=rows))
    value=performance(p,rows,n)
    print("TT478 independent final",value["candidate"],value["variation_span_fraction"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","run","report"));p.add_argument("--core",type=int,default=3)
    a=p.parse_args()
    import os
    os.sched_setaffinity(0,{a.core})
    if a.mode=="seal":
        enroll()
    elif a.mode=="run":
        run(a.core)
    else:
        p=enroll();d=_read(TAPE)
        if d["plan_sha256"]!=_hash(PLAN):raise ValueError("Tape belongs to another assignment")
        performance(p,d["rows"],d["completed_blocks"])
