"""Paired prospective transfer of the intact TT216 learner onto corrected TT256."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt216_long_online_course as course
from . import tt243_full_table as bench
from . import tt256_reachable_opponent as opp
from . import tt256_reachable_qualification as qualification
from . import tt37_joint_report as witness
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_curriculum import card, opening_candidates
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import paired_delta

ROOT=Path("artifacts/tt260_reachable_transfer")
PLAN=ROOT/"protocol.json"
RESULT=ROOT/"results.json"
PROOF=ROOT/"witnesses.json"
AGES=("age0","age216")
SOURCE={AGES[0]:course.SOURCE,AGES[1]:course.ROOT/"live-216.json.gz"}
LABELS={AGES[0]:course.transfer.CACHE,AGES[1]:course.ROOT/"reuse-216.json"}
LINEAGE=(
    SOURCE["age216"], SOURCE["age0"],
    Path("artifacts/tt143_carry_the_teacher/teacher.json.gz"),
    Path("artifacts/tt124_contact_curriculum/sustain-final.json"),
    Path("artifacts/tt111_fresh_continuation/live-120.json.gz"),
    Path("artifacts/tt107_continued_interception/live.json.gz"),
    Path("artifacts/tt51_point_transfer/after-09.json.gz"),
    Path("artifacts/tt46_search/practice-48.json.gz"),
    Path("artifacts/tt42/learning.json.gz"),
)
LEARNER=course.base.course.campaign.stream.learner
SCHOOLS=(
    LEARNER.course.mpc.BANK.with_suffix(".json"), LEARNER.course.PRACTICE.with_suffix(".json"),
    Path("artifacts/tt37/rebound-quality.json"),
    Path("artifacts/tt124_contact_curriculum/protocol.json"),
    Path("artifacts/tt124_contact_curriculum/regulation.protocol.json"),
    Path("artifacts/tt124_contact_curriculum/sustain.protocol.json"),
)
OTHER_PANELS=(
    course.PLAN, course.transfer.PLAN, bench.PLAN,
    qualification.PLAN, Path("artifacts/tt235_public_early_rallies/protocol.json"),
    Path("artifacts/tt240_new_stream_retention/protocol.json"),
    Path("artifacts/tt247_progressive_table/protocol.json"),
    Path("artifacts/tt255_intermediate_transfer/protocol.json"),
    Path("artifacts/tt257_bound_games/protocol.json"),
)
N=12
CAP=240
SEED=260021226
CORRECTED="3e898a53e088be9ef0bb42392419910e875803517a08d17fbd1f980ee7922ffa"


def bank(s):
    return s.with_suffix("").with_suffix(".npz")


def rosters(doc):
    if isinstance(doc,list):
        for row in doc:
            yield from rosters(row)
    elif isinstance(doc,dict):
        if "id" in doc and isinstance(doc["id"],int):
            yield doc
            return
        for k in ("practice","assessment","cards","cases","games","roster","held","card","rows",
                  "held_openings","held_replies","diagnostic","practice_bounces"):
            if k in doc and (k!="rows" or not doc.get("cards")):
                yield from rosters(doc[k])


def ancestry():
    for i,l in enumerate(LINEAGE):
        doc=_read(l)
        expected=_hash(LINEAGE[i+1]) if i+1<len(LINEAGE) else None
        if (doc.get("carry_sha256") or doc.get("origin_receipt_sha256")) != expected:
            raise ValueError(f"Causal lineage link changed at {l}")
        if len(doc["rows"])>len(doc["cards"]):
            raise ValueError(f"Incomplete visit roster at {l}")
        yield (l,doc)


def identity():
    qual=_read(qualification.OUTPUT)
    actual=_hash(opp.ATLAS)
    if (actual!=CORRECTED or _read(qualification.PLAN)["atlas_sha256"]!=actual
            or qual["atlas_sha256"]!=actual or qual["protocol_sha256"]!=_hash(qualification.PLAN)
            or qual["schema"]!=opp.PROFILE or len(qual["rows"])!=12):
        raise ValueError("Requires the corrected, independently qualified TT256 opponent")


def states():
    docs={a:_read(p) for a,p in SOURCE.items()}
    if len(docs["age0"]["rows"])!=24 or len(docs["age216"]["rows"])!=216 or docs["age216"]["cards"]!=_read(course.PLAN)["practice"]:
        raise ValueError("Missing exact TT216's full attained endpoints")
    for a,d in docs.items():
        if d["checkpoint_sha256"]!=_hash(bank(SOURCE[a])):
            raise ValueError("Recorded frozen motor bank bytes changed")
    lookup={a:_read(p) for a,p in LABELS.items()}
    if (course.base.examples(docs["age0"]["rows"])[-course.base.CAPACITY:]!=lookup["age0"]
            or (lookup["age0"]+course.base.examples(docs["age216"]["rows"]))[-course.base.CAPACITY:]!=lookup["age216"]):
        raise ValueError("Saved lookup does not reconstruct from the exact experienced motor reuse chronology")
    motor=docs["age0"]["rows"][-1]["memory"]["after"]
    for q in docs["age216"]["rows"]:
        if q["memory"]["before"]!=motor:
            raise ValueError("Original 216-game memory is not continuous")
        motor=q["memory"]["after"]
    return {a:d["rows"][-1]["memory"]["after"] for a,d in docs.items()},lookup


def seal():
    identity()
    motor,lookup=states()
    used,old_seeds=set(),set()
    def exclude(entries):
        for q in entries:
            used.add(q["id"])
            old_seeds.update(int(q[k]) for k in ("seed","reply_seed") if k in q)
    for l,doc in ancestry():
        exclude(doc["cards"][:len(doc["rows"])])
    for f in (*SCHOOLS,*OTHER_PANELS):
        if not f.exists():
            raise ValueError(f"Missing prospective training or panel exclusion document {f}")
        d=_read(f)
        exclude(rosters(d))
    atlas=_read(opp.ATLAS)
    used.update(atlas["source_releases"])
    shots=LEARNER.course.mpc.measured_launches(bench.FEEDS)
    def fp(i):
        return tuple(v for k,v in sorted(shots[i].items()) if k!="id")
    seen={fp(s) for s in used if s in shots}
    eligible=[]
    for s in sorted({q["id"] for q in opening_candidates(shots)}):
        v=fp(s)
        if v not in seen:
            seen.add(v)
            eligible.append(s)
    if len(eligible)<N:
        raise ValueError("Too few fully training and panel-disjoint measured starts")
    rng=np.random.default_rng(SEED)
    def draw():
        while (x:=int(rng.integers(1,2**30))) in old_seeds:
            continue
        old_seeds.add(x)
        return x
    cards=[dict(card(int(s),"full",i,draw()),opening="random",profile="reach",reply_seed=draw())
           for i,s in enumerate(rng.permutation(eligible)[:N])]
    format_sources=(Path(opp.__file__).resolve().relative_to(Path.cwd()), opp.ATLAS,
                    qualification.PLAN, qualification.OUTPUT,
                    Path("scripts/experimental/tt253_native_bounce.py"),
                    Path("scripts/experimental/tt253_native_bounce.cpp"),
                    bench.FEEDS, LEARNER.course.OPTIC, LEARNER.course.PRACTICE,LEARNER.course.mpc.BANK,
                    LEARNER.season.fresh.RISK,Path("scripts/experimental/tt198_reused_motion_credit.py"),
                    Path(__file__).resolve().relative_to(Path.cwd()))
    p=dict(schema="tt260-stock-reach-forward-transfer-v1", assessment=cards,
           shots=[shots[s["id"]] for s in cards], eligible=len(eligible), excluded=sorted(used), seed=SEED, cap=CAP,
           opponent=dict(profile=opp.PROFILE, atlas=CORRECTED, qualification=_hash(qualification.OUTPUT)),
           status={a:dict(bank=motor[a], cache_size=len(lookup[a]),cache_digest=digest_json(lookup[a]))
                   for a in AGES},
           inputs={str(f):_hash(f) for f in (*LINEAGE,*SCHOOLS,*OTHER_PANELS,*format_sources,
                                          *LABELS.values(),*(bank(s) for s in SOURCE.values()))},
           premise="Forward transfer, not new training: use TT198's exact attained age-zero motor bank and lookup and TT216's exact attained after-216 bank and lookup. Neither updates in the examination. Fully independent natural points on the corrected TT256 mechanically supported reachable law, unchanged stock fixture, public sensors, 240 alternating safety ceiling. Match opening measured feed and independent opening and reply streams between ages. One predeclared permutation of ordinary measured starts never used by either acquired lineage, either demonstration bank, corrected-atlas sources or the named prior held cohorts. Require exact nine-component measured launch uniqueness. Include every assigned opening fault, side fault and zero game. Distinguish actual matched receives from later diverging physics.",
           criteria="Report total, median, count reaching 5/15/30/100, physical duration, final native endpoint, actual exact matched opening rescues, and paired release-bootstrap uncertainty. Assess consecutive halves separately. A better mean alone is not an improvement in typical play. A positive paired consistency screen requires ≥1 higher median and ≥1 more points reaching 5, no fewer reaching 15, and no lower own total in either half. A 100-return native independent witness is separate. At most twelve paired points, no favorable roster extension.")
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError("Changed seal")
    _write(PLAN,p)
    print("TT260 sealed",len(eligible),"eligible,",[c["id"] for c in cards],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p["inputs"].items()):
        raise ValueError("Pinned opponent, model, evidence or source changed")
    return p


def labels(actor):
    return [dict(motion=s,query=q.tolist(),paid=p) for s,q,p in actor.uses.labeled_history()]


def validate_row(a,before,c,row,profile,cap):
    if a.launches!=before+1 or row["placements"]["card"]!=c:
        raise ValueError("Not one uninterrupted registered point")
    if audit(row["events"],opening_side=1)!=row["score"]:
        raise ValueError("Authoritative referee score differs")
    requests=row["placements"]["requested"]
    hits=[e for e in row["events"] if e["kind"]=="contact" and e.get("side")==1]
    for i,d in enumerate(requests):
        if d["leg"]!=i or d["target"]!=list(opp.draw(c,i)) or d["draw"]!=opp.PROFILE:
            raise ValueError("Not the same independent corrected TT256 law")
        if i and (d["reception"]>len(hits) or d["reception"]<=requests[i-1]["reception"]
                  or hits[d["reception"]-1]["time"]>d["time_s"]):
            raise ValueError("Request is not tied to a new real reception")
    ends=[e for e in row["events"] if e["kind"] in ("point","timeout","let")]
    if not ends and row["score"]["returns"]<cap:
        raise ValueError("Incomplete native point")
    sec=float(a.data.time)
    steps=len(row["actions"])
    if (steps-1)*a.control_dt-1.e-6>sec or sec>steps*a.control_dt+1.e-6:
        raise ValueError("Missing controls or reset clock")
    row["tt243"]=dict(profile=profile,stop=ends[-1]["kind"] if ends else "return_cap",native_game_s=sec,
                      native_steps=a.steps,event_sha256=digest_json(row["events"]),launches=1,
                      far_plan=a.partner.reports,
                      far_motor=dict(observed_speed_mps=a.partner.max_speed,
                                     observed_angular_speed_rad_s=a.partner.max_angular_speed,
                                     observed_force_n=a.partner.max_force))


def run(age):
    p=checked()
    out=ROOT/(age+".json.gz")
    if out.exists():
        d=_read(out)
        if (d["cards"]!=p["assessment"] or d["carry_sha256"]!=_hash(SOURCE[age])
                or any(r["tt260"]!=p["status"][age] for r in d["rows"])):
            raise ValueError("Assessment receipt changed")
        if len(d["rows"])==N:
            return
    state=p["status"][age]
    prior=_read(LABELS[age])
    core=LEARNER.course.mpc.play
    def actor(*a,**kw):
        return course.base.Player(*a,prior_examples=prior,**kw)
    def instrument(*a,**kw):
        model=a[10]
        if digest_json(labels(model))!=state["cache_digest"]:
            raise ValueError("Wrong live retrieval outcome table")
        r=core(*a,**kw)
        if (course.base.examples([r]) or digest_json(labels(model))!=state["cache_digest"]
                or r["memory"]["before"]!=state["bank"] or r["memory"]["after"]!=state["bank"]):
            raise ValueError("Assessment changed one or both acquired states")
        r["tt260"]=state
        print("TT260",age,a[7]["id"],r["score"]["learner"],r["score"]["opponent"],
              round(r["runtime_cpu_s"],2),flush=True)
        return r
    args=Namespace(n=N,mode="frozen",deck="assessment",cap=CAP,feeds=bench.FEEDS,resume=out.exists())
    with (patch.object(bench,"full",opp),patch.object(bench,"validate_row",validate_row),
          patch.object(LEARNER.course.mpc,"play",instrument)):
        bench.evaluate(args,SOURCE[age],PLAN,out,actor=actor)


def fingerprint(offer):
    return digest_json([offer[k] for k in ("far_contact","near_bounce","receive_line")])


def compare(c,a,b):
    offers=[x["placements"]["delivered"] for x in (a,b)]
    paired=[]
    for u,v in zip(*offers):
        if fingerprint(u)!=fingerprint(v):
            continue
        i=u["leg"]
        paid=[bool(z["near_landed"]) for z in (u,v)]
        answered=[paid[j] and len(offers[j])>i+1 for j in range(2)]
        paired.append(dict(leg=i,paid=paid,answered=answered,fingerprint=fingerprint(u)))
    return dict(id=c["id"],own=[r["score"]["learner"] for r in (a,b)],
                opponent=[r["score"]["opponent"] for r in (a,b)],
                legal_opening=[bool(q) for q in offers], exact_offers=paired,
                duration=[r["tt243"]["native_game_s"] for r in (a,b)])


def summarize(rows):
    y=[r["score"]["learner"] for r in rows]
    f=[r["score"]["opponent"] for r in rows]
    sec=[r["tt243"]["native_game_s"] for r in rows]
    shots=[x for r in rows for x in r["placements"]["delivered"]]
    fail=Counter()
    for r in rows:
        e=next((e for e in reversed(r["events"]) if e["kind"] in ("point","let","timeout")),{})
        fail[e.get("reason",r["tt243"]["stop"])]+=1
    return dict(games=len(rows),own=sum(y),opponent=sum(f),alternating=sum(y)+sum(f),
                median=float(np.median(y)),zero=y.count(0),best=max(y),
                threshold={str(i):sum(n>=i for n in y) for i in (1,5,15,30,50,100)},
                best_alternating=max(a+b for a,b in zip(y,f,strict=True)),
                terminal=dict(fail),legal_opens=sum(bool(r["placements"]["delivered"]) for r in rows),
                offered=len(shots),touch=sum(z["near_contact"] is not None for z in shots),
                paid=sum(z["near_landed"] for z in shots),
                duration_s=dict(median=float(np.median(sec)),best=max(sec),total=sum(sec)),
                cost=dict(control_count=sum(len(r["actions"]) for r in rows),
                          cpu_s=sum(r["runtime_cpu_s"] for r in rows),
                          game_wall_s=sum(r["tt243"]["wall_s"] for r in rows)),
                lookup_use={k:sum(r["planner"].get(k,0) for r in rows)
                            for k in ("reuse_queries","changed_slate","replaced_root")})


def documents():
    p=checked()
    out={}
    for a in AGES:
        f=ROOT/(a+".json.gz")
        if f.exists():
            d=_read(f)
            if d["cards"]!=p["assessment"] or d["carry_sha256"]!=_hash(SOURCE[a]):
                raise ValueError("Sealed comparison inputs differ")
            for c,r in zip(d["cards"],d["rows"]):
                if (r["tt260"]!=p["status"][a] or r["tt243"]["event_sha256"]!=digest_json(r["events"])
                        or audit(r["events"],opening_side=1)!=r["score"]):
                    raise ValueError("Receipt changed")
            out[a]=d
    return p,out


def report():
    p,docs=documents()
    rows={a:d["rows"] for a,d in docs.items()}
    out=dict(protocol=_hash(PLAN),complete=len(rows)==2 and all(len(r)==N for r in rows.values()),
             source={a:_hash(ROOT/(a+".json.gz")) for a in docs},
             cohorts={a:summarize(r) for a,r in rows.items() if r})
    n=min((len(rows.get(a,[])) for a in AGES))
    if n:
        pairs=[compare(c,a,b) for c,a,b in zip(p["assessment"],*(rows[q] for q in AGES))]
        exact=Counter()
        for x in pairs:
            for z in x["exact_offers"]:
                stage="opening" if z["leg"]==0 else "later"
                exact[f"{stage}/{int(z['paid'][0])}_to_{int(z['paid'][1])}"]+=1
        delta=[z["own"][1]-z["own"][0] for z in pairs]
        halves=[sum(delta[:N//2]),sum(delta[N//2:])]
        seconds=[z["duration"][1]-z["duration"][0] for z in pairs]
        paired_seconds=paired_delta(seconds)
        paired_seconds["sum"]=sum(seconds)
        out.update(n_paired=n, pairs=pairs, paired=paired_delta(delta), paired_blocks=halves,
                   paired_seconds=paired_seconds,
                   exact=dict(exact),
                   changed_opening=[dict(id=p["id"],flip=z) for p in pairs for z in p["exact_offers"]
                                    if z["leg"]==0 and z["paid"][0]!=z["paid"][1]],
                   paired_leave_one_out_range=[sum(delta)-max(delta),sum(delta)-min(delta)])
        a,b=(out["cohorts"][x] for x in AGES)
        out["consistency_screen"]=bool(out["complete"] and b["median"]>=a["median"]+1
                and b["threshold"]["5"]>=a["threshold"]["5"]+1 and b["threshold"]["15"]>=a["threshold"]["15"]
                and min(halves)>=0)
    _write(RESULT,out)
    print({k:v for k,v in out.items() if k not in ("pairs",)},flush=True)


def verify():
    p,docs=documents()
    s=_read(RESULT)
    if not s["complete"]:
        raise ValueError("Cannot qualify from an unfinished comparison")
    flips={v["id"] for v in s["changed_opening"]}
    selected=[]
    for a,d in docs.items():
        j=max(range(N),key=lambda i:d["rows"][i]["score"]["learner"])
        chosen=flips|{d["cards"][j]["id"]}
        for c,r in zip(d["cards"],d["rows"],strict=True):
            if c["id"] in chosen or r["score"]["learner"]>=100:
                selected.append((a,d["ready"],c,r))
    proof=[]
    seen={}
    with patch.object(witness,"arena",opp.arena):
        for a,ready,c,row in selected:
            key=(c["id"],digest_json(row["actions"]),digest_json(row["events"]))
            if key not in seen:
                result=witness.replay_case(ready,"random",c,row)
                if result["event_sha256"]!=row["tt243"]["event_sha256"]:
                    raise ValueError("Changed native action tape or event receipt")
                seen[key]=result
            proof.append(dict(age=a,id=c["id"],proof=seen[key]))
            _write(PROOF,dict(protocol=_hash(PLAN),complete=False,native_replays=len(seen),proofs=proof))
    _write(PROOF,dict(protocol=_hash(PLAN),complete=True,native_replays=len(seen),proofs=proof))
    print("TT260 final native proofs",len(seen),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","report","verify",*AGES))
    args=parser.parse_args()
    if args.stage in AGES:
        run(args.stage)
    else:
        globals()[args.stage]()
