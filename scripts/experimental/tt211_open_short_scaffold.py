"""Open the rally length of a real short-trained learner and measure retained and current credit."""
import argparse
from ast import literal_eval
from collections import Counter
from pathlib import Path
from time import monotonic,process_time
from unittest.mock import patch

import numpy as np

from . import tt187_continued_ordinary_skill as full, tt189_short_exposure as drill
from .tt4_transfer_trial import _hash,_read,_write
from .tt39_rally_witness import witness
from .tt109_course_gzip import CourseGzip
from .tt111_course_report import paired_delta,summarize,validate
from .tt120_native_continuation import ContinuePlayer
from .tt165_rally_age import effects
from .tt80_course_report import matched_subset

ROOT=Path("artifacts/tt211_open_short_scaffold")
PLAN=ROOT/"protocol.json"
START=drill.boundary(294)
FULL_LIVE=full.ROOT/"live.json.gz"
LIVE=ROOT/"live.json.gz"
N=32
PROBE=(0,8,16,24)
SEED=211301819
course,season=drill.course,drill.season
mpc=course.mpc
weights=drill.weights


def output(name):
    return ROOT/f"{name}.json.gz"


def snap(i):
    return ROOT/f"same-start-{i+1:02}.json"


def freeze():
    return (output("before"),output("after"))


def seal(feeds):
    ROOT.mkdir(exist_ok=True,parents=True)
    roster=_read(full.PLAN)["practice"]
    original=_read(FULL_LIVE)
    acquire=_read(START)
    d=drill.checked()
    # Use only the checkpoint actually reached under the full short schedule.
    if len(drill.audit_drills(294,d)["rows"])!=123 or _hash(weights(START))!=acquire["checkpoint_sha256"]:
        raise ValueError("Wrong retained cap-trained source")
    if roster!=original["cards"] or len(original["rows"])!=len(roster) or original["carry_sha256"]!=_hash(full.START):
        raise ValueError("Need TT187's actual ordinary extended course and beginning bank")
    if len({c["id"] for c in roster[:N]})!=N or len(roster)!=96:
        raise ValueError("Need the original prospective first 32 distinct continuation cases")
    feeds_raw=mpc.measured_launches(feeds)
    fp=lambda c: tuple(v for k,v in sorted(feeds_raw[c["id"]].items()) if k!="id")
    prior_practice=_read(START)["cards"]
    old={c["id"] for c in prior_practice}
    old_shots={fp(c) for c in prior_practice}
    if old&{c["id"] for c in roster} or old_shots&{fp(c) for c in roster}:
        raise ValueError("Continuation releases already entered the first learning histories")
    used=old|{c["id"] for c in roster}
    shapes=old_shots|{fp(c) for c in roster}
    reserves=full.PLAN
    origins={}
    def candidates(plan,key):
        return [c for c in _read(plan)[key] if c["id"] not in used and fp(c) not in shapes]
    independent=candidates(drill.late.PLAN,"assessment")
    familiar=candidates(drill.early.PLAN,"assessment")
    if len(independent)!=12 or len(familiar)<4:
        raise ValueError("Need the same disjoint measured exam roster")
    rng=np.random.default_rng(SEED)
    ids=rng.choice(len(familiar),4,replace=False)
    old_draws={c["seed"] for c in roster+independent+familiar+prior_practice}
    old_reply={c["reply_seed"] for c in roster+independent+familiar+prior_practice}
    def unseen(exclude):
        i=int(rng.integers(1,2**30))
        while i in exclude:
            i=int(rng.integers(1,2**30))
        exclude.add(i)
        return i
    release=[(c,"TT180") for c in independent]+[(familiar[int(i)],"TT157") for i in ids]
    held=[]
    for i,k in enumerate(rng.permutation(len(release))):
        c,label=release[int(k)]
        held.append(dict(drill.history.learner.trial.card(c["id"],"full",i,unseen(old_draws)),
                         reply_seed=unseen(old_reply),profile="reach",opening="random"))
        origins[str(c["id"])]=label
    if len({fp(c) for c in held})!=16 or len({c["id"] for c in held})!=16:
        raise ValueError("Measured exam releases are not distinct")
    files=(START,weights(START),drill.PLAN,full.START,weights(full.START),reserves,FULL_LIVE,
           drill.late.PLAN,drill.early.PLAN,feeds,mpc.BANK,course.OPTIC,course.PRACTICE,season.fresh.RISK)
    p=dict(schema="tt211-open-short-scaffold-ordinary-full-physics-1",practice=roster[:N],assessment=held,
           exam_origin=origins,probe_indices=list(PROBE),starting_serial=acquire["serial"],
           starting_digest=acquire["rows"][-1]["memory"]["after"],
           input_sha256={str(p):_hash(p) for p in files},
           hypothesis="A real 294-receive short-actuation curriculum yielded more five-return tests but fewer deep tests. Now release the three-return cap and let the same ordinary reward learner grow complete points. Use exactly TT187 live assignments 1–32 with full continuous reactive TT37, normal 240 alternation safety ceiling, original geometry, camera, controls and learning. The archived long-practice branch is an equal past receive-dose reference on these exact 32 new episodes, not a claim of equal number of future arrivals. Independently freeze both exact short starting and attained banks on every one of 16 measured starts physically absent from both original practice histories and all 96 TT187 practice cases. Use 12 surviving independent TT180 release recordings and four TT157 holdouts picked without scores; every target stream is freshly redrawn. Report each of the two prior examination sources separately as well as all 16.",
           probes="Save the exact live-start bank before points 1,9,17,25, as assigned before play. Reissue each full point separately with the ordinary actor, but frozen reward updates and no memory reset inside it. Before any first action departure from the live result, require matching native physical history and at least one real own reward already received. Report same incoming and full scores, and do not extrapolate four cases to the whole course.",
           advance="Assess whether full continuation improves retained median and 15-return survival without losing early access on this fixed held roster. No continuation choices based on intermediate scores. Independently replay exact gained same-incoming pairs, the strongest aggregate-supported new exam win and any new 68+ whole point. No extra training sweeps.")
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError("Changed prospectively assigned course")
    _write(PLAN,p)
    print("sealed",len(p["practice"]),len(held),"starting serial",acquire["serial"],"held",[c["id"] for c in held],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p["input_sha256"].items()):
        raise ValueError("Changed sealed source/standard")
    return p


def train(feeds):
    p=checked()
    rows=_read(LIVE)["rows"] if LIVE.exists() else []
    index=len(rows)
    if index==N:
        return
    start_wall,start_cpu=monotonic(),process_time()
    ordinary=mpc.play
    def play(*args,**kwargs):
        nonlocal index
        model=args[10]
        card=args[7]
        if index in PROBE:
            path=snap(index)
            checksum=course.save(model,weights(path))
            row=dict(cards=p["practice"][:index],serial=model.serial,boundary=index,
                     rows=[dict(memory=dict(after=model.priors.digest()))],
                     checkpoint_sha256=checksum)
            if path.exists() and _read(path)!=row:
                raise ValueError("Saved same-bank paired checkpoint changed")
            _write(path,row)
        t=monotonic()
        row=ordinary(*args,**kwargs)
        validate(card,row)
        if row["events"][-1]["kind"] not in ("point","timeout","let") and row["score"]["returns"]<240:
            raise ValueError("Point was not a complete full-game comparison")
        row["opening_scaffold"]=dict(ordinal=index+1,actor_wall_s=monotonic()-t,
                                     attempts=len(drill.received(row)),practice_cap_removed=True)
        index+=1
        return row
    a=argparse.Namespace(feeds=feeds,cap=240,mode="live",deck="practice",n=N,resume=LIVE.exists())
    with (patch.object(season,"Player",ContinuePlayer),patch.object(mpc,"play",play),
          patch.object(course,"_checkpoint_writer",lambda _a:CourseGzip())):
        drill.history.learner.evaluate(a,START,PLAN,LIVE)
    timing=ROOT/"training-cost.json"
    segments=_read(timing)["invocations"] if timing.exists() else []
    segments.append(dict(first_ready_point=len(rows)+1,last_completed=index,cpu_s=process_time()-start_cpu,wall_s=monotonic()-start_wall))
    _write(timing,dict(invocations=segments))
    if index!=N or len(_read(LIVE)["rows"])!=N:
        raise ValueError("Not all scheduled native games executed")


def assess(name,feeds):
    p=checked()
    base=START if name=="before" else LIVE
    if name=="after" and len(_read(base)["rows"])!=N:
        raise ValueError("The true full 32-game learner is not finished")
    path=output(name)
    a=argparse.Namespace(feeds=feeds,cap=240,mode="frozen",deck="assessment",n=len(p["assessment"]),resume=path.exists())
    with patch.object(season,"Player",ContinuePlayer):
        drill.history.learner.evaluate(a,base,PLAN,path)


def run_probes(feeds):
    p=checked()
    d=_read(LIVE)
    if len(d["rows"])!=N:
        raise ValueError("Use the fixed all-game teacher course before calling the causal probes")
    for i in PROBE:
        base=snap(i)
        checkpoint=_read(base)
        if (_hash(weights(base))!=checkpoint["checkpoint_sha256"] or checkpoint["serial"]!=p["starting_serial"]+i
            or checkpoint["rows"][-1]["memory"]["after"]!=d["rows"][i]["memory"]["before"]):
            raise ValueError("Frozen probe has a different starting bank")
        roster=p["practice"][i:i+1]
        plan=ROOT/f"paired-{i+1:02}-plan.json"
        schedule=dict(assessment=roster,scope="Frozen same-bank native comparison to the planned live point",parent=_hash(PLAN))
        if plan.exists() and _read(plan)!=schedule:
            raise ValueError("Changed actual same-bank contrast")
        _write(plan,schedule)
        path=output(f"paired-{i+1:02}")
        if path.exists() and len(_read(path)["rows"])==1:
            continue
        a=argparse.Namespace(feeds=feeds,cap=240,mode="frozen",deck="assessment",n=1,resume=path.exists())
        with patch.object(season,"Player",ContinuePlayer):
            drill.history.learner.evaluate(a,base,plan,path)


def compared(cards,a,b):
    deltas=[y["score"]["learner"]-x["score"]["learner"] for x,y in zip(a,b,strict=True)]
    la=dict(cards=cards,rows=a); lb=dict(cards=cards,rows=b)
    return dict(delta=paired_delta(deltas),same=matched_subset(a,b),depth=effects(la,lb),release_deltas=deltas)


def id_line(doc,cards,bank,frozen):
    if doc["cards"]!=cards or len(doc["rows"])!=len(cards):
        raise ValueError("Incomplete actual assigned games")
    for c,r in zip(cards,doc["rows"],strict=True):
        validate(c,r)
        if r["memory"]["before"]!=bank or frozen and r["memory"]["after"]!=bank:
            raise ValueError("Carried acquired memory unexpectedly reset")
        bank=r["memory"]["after"]
    return bank


def exploration(rows):
    s=drill.training_summary(rows,False)
    s["gameplay_wall_s"]=sum(r["opening_scaffold"]["actor_wall_s"] for r in rows) if all("opening_scaffold" in r for r in rows) else None
    return s


def report():
    p=checked()
    cards=p["practice"]
    live=_read(LIVE)
    current=id_line(live,cards,p["starting_digest"],False)
    if live["checkpoint_sha256"]!=_hash(weights(LIVE)):
        raise ValueError("Current attained memory replaced")
    old=_read(FULL_LIVE)["rows"][:N]
    continued=live["rows"]
    old_origin=_read(full.START)["rows"][-1]["memory"]["after"]
    id_line(dict(cards=cards,rows=old),cards,old_origin,False)
    held=p["assessment"]
    base_is=[_read(x) for x in freeze()]
    for g,initial in zip(base_is,(p["starting_digest"],current),strict=True):
        id_line(g,held,initial,True)
    qa,qb=[s["rows"] for s in base_is]
    effects_by_origin={}
    for label in ("TT157","TT180"):
        ids=[i for i,c in enumerate(held) if p["exam_origin"][str(c["id"])]==label]
        effects_by_origin[label]=compared([held[i] for i in ids],[qa[i] for i in ids],[qb[i] for i in ids])
    immediate={}
    cpu=0
    for i in PROBE:
        path=output(f"paired-{i+1:02}")
        no=_read(path)
        real=continued[i]
        c=cards[i]
        id_line(no,[c],real["memory"]["before"],True)
        z=no["rows"][0]
        before=z["actions"]; after=real["actions"]
        t=next((k for k,(u,v) in enumerate(zip(before,after)) if u!=v),None)
        u=[e for e in z["events"] if t is None or e["step"]<=t]
        v=[e for e in real["events"] if t is None or e["step"]<=t]
        if u!=v:
            raise ValueError("Same-bank diagnostic histories disagree before the first changed action")
        prior=mpc.audit(u,opening_side=1)["learner"]
        if t is not None and prior<1:
            raise ValueError("Learning changed motor decisions before any actual own reward")
        cpu+=z["runtime_cpu_s"]
        immediate[str(i+1)]=dict(id=c["id"],before=z["score"]["learner"],after=real["score"]["learner"],
             opponent_before=z["score"]["opponent"],opponent_after=real["score"]["opponent"],change_tick=t,
             prior_paid=prior,same=matched_subset([z],[real]),frozen_sha=_hash(path),bank_snapshot=_hash(weights(snap(i))),
             commands_before=[] if t is None else before[max(0,t-2):t+4],
             commands_after=[] if t is None else after[max(0,t-2):t+4])
    with np.load(weights(LIVE)) as z:
        serial=int(z["serial"])
        ids=[t[1] for t in map(literal_eval,z["tags"]) if t[0]=="live"]
    if serial!=p["starting_serial"]+N:
        raise ValueError("Wrong uninterrupted point calendar")
    tagged=dict(old_short_rows=sum(i<=p["starting_serial"] for i in ids),
                new_earlier_than_last8_rows=sum(p["starting_serial"]<i<=serial-8 for i in ids),
                new_last8_rows=sum(i>serial-8 for i in ids),counts_by_point=dict(sorted(Counter(ids).items())))
    _write(ROOT/"results.json",dict(plan=_hash(PLAN),continued_bank=dict(serial=serial,digest=current,
             sha256=_hash(weights(LIVE)),composition=tagged),
        live_exposure=dict(prior_equal_receives=294,own=exploration(continued),historical_unrestricted=exploration(old),
                           process=_read(ROOT/"training-cost.json")),
        paired_live=compared(cards,old,continued),training_pair_scores={k:summarize(cards,r) for k,r in (("short_then_open",continued),("full_then_open",old))},
        chronological_live_blocks=[dict(first=i+1,last=i+16,
             full_then_open=summarize(cards[i:i+16],old[i:i+16]),short_then_open=summarize(cards[i:i+16],continued[i:i+16]),
             pair=compared(cards[i:i+16],old[i:i+16],continued[i:i+16])) for i in (0,16)],
        held=dict(before=summarize(held,qa),after=summarize(held,qb),effects=compared(held,qa,qb),
                  by_origin=effects_by_origin,before_sha=_hash(freeze()[0]),after_sha=_hash(freeze()[1])),
        same_bank_probes=dict(games=immediate,probe_cpu_s=cpu,delta=paired_delta([r["after"]-r["before"] for r in immediate.values()]))))
    r=_read(ROOT/"results.json")
    print("TT211 live TT187 vs short-open",r["training_pair_scores"]["full_then_open"]["own"],r["training_pair_scores"]["short_then_open"]["own"],
          "held short",r["held"]["before"]["own"],r["held"]["after"]["own"],"same-bank",r["same_bank_probes"]["delta"],flush=True)


def verify():
    p=checked()
    results=_read(ROOT/"results.json")
    held=p["assessment"]
    h_a,h_b=(_read(w)["rows"] for w in freeze())
    d=[y["score"]["learner"]-x["score"]["learner"] for x,y in zip(h_a,h_b,strict=True)]
    landmark=int(np.argmax(d)) if sum(d)>0 else None
    found={}
    def replay(path,index,c,role):
        target=ROOT/f"{role}-cad.json"
        if not target.exists():
            witness(path,c["id"],target,False,index)
        r=_read(target)
        if r["launches"]!=1 or r["clearance"]["penetration_samples"]:
            raise ValueError("Native CAD proof failed")
        found[target.name]=_hash(target)
    for i,c in enumerate(held):
        if i==landmark or matched_subset([h_a[i]],[h_b[i]])["outcomes"].get("0_to_1",0):
            for stage,path in zip(("before","after"),freeze(),strict=True):
                replay(path,i,c,f"held-{i+1:02}-{stage}")
        if h_b[i]["score"]["learner"]>=68:
            replay(freeze()[1],i,c,f"held-{i+1:02}-after")
    old=_read(FULL_LIVE)["rows"][:N]
    for i,(c,r) in enumerate(zip(p["practice"],_read(LIVE)["rows"],strict=True)):
        if matched_subset([old[i]],[r])["outcomes"].get("0_to_1",0):
            replay(FULL_LIVE,i,c,f"live-{i+1:02}-unrestricted-origin")
            replay(LIVE,i,c,f"live-{i+1:02}-short-origin")
        if r["score"]["learner"]>=68:
            replay(LIVE,i,c,f"live-{i+1:02}")
    for key,probe in results["same_bank_probes"]["games"].items():
        if probe["same"]["outcomes"].get("0_to_1",0) or probe["after"]>probe["before"]:
            i=int(key)-1
            replay(LIVE,i,p["practice"][i],f"fast-{i+1:02}-active")
            replay(output(f"paired-{i+1:02}"),0,p["practice"][i],f"fast-{i+1:02}-frozen")
    _write(ROOT/"native-verification.json",dict(plan=_hash(PLAN),proofs=found))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","train","before","after","probe","report","verify"))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    a=p.parse_args()
    if a.stage=="seal": seal(a.feeds)
    elif a.stage=="train": train(a.feeds)
    elif a.stage in ("before","after"): assess(a.stage,a.feeds)
    elif a.stage=="probe": run_probes(a.feeds)
    elif a.stage=="report": report()
    elif a.stage=="verify": verify()
