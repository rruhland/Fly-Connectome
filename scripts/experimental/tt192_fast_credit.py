"""Inspect the source of two exact held TT180 first-return recoveries."""

import argparse
import sys
from ast import literal_eval
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import tt180_retained_rally_skill as origin
from .tt153_memory_trace import Lineage, lineage
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows
from .tt54_training_speedups import enabled
from .tt120_native_continuation import ContinuePlayer
from .tt111_course_report import validate
from .tt80_course_report import matched_subset
from .tt129_failed_context import incoming
from .tt31_curriculum import opening_candidates, card as ordinary_card

ROOT = Path("artifacts/tt192_fast_credit")
PLAN, TRACE, OUT = (ROOT/p for p in ("protocol.json","ancestry.json.gz","first-offer.json.gz"))
RESCUES = origin.ROOT/"held-rescues.json"
SOURCES = origin.SOURCES
BASIC = origin.retention.course.learner
course, season, mpc = BASIC.course, BASIC.season, BASIC.course.mpc
IDS = (2789,10848)
NAMES = ("evict","short","long")
METHOD = ROOT/"branches.protocol.json"
HELD = ROOT/"disjoint.json.gz"
FEEDS = Path("/tmp/tt25-rallies.json")


def weights(p):
    return p.with_suffix("").with_suffix(".npz")


def bank_info():
    s={}
    for k,p in SOURCES.items():
        with np.load(weights(p)) as f:
            s[k]=int(f["serial"])
    assert s==dict(before=393,after=441)
    pre, post = [load_rows(SOURCES[k]) for k in ("before","after")]
    train=_read(SOURCES["after"])
    if len(train["rows"])!=48 or len(pre)!=768 or len(post)!=768:
        raise ValueError("The proper chronological TT180 bank did not load")
    if train["rows"][0]["memory"]["before"]!=BASIC.bank_model(pre,s["before"]).priors.digest():
        raise ValueError("The 48-game lineage did not start with the pre-update bank")
    refs=defaultdict(list); meta={}
    for i,(x,g,tag) in enumerate(post):
        if tag[0]!="live" or tag[1]<=s["before"] or tag==post[0][2]:
            continue  # the oldest retained group may have been clipped by rolling eviction
        j=tag[1]-s["before"]-1
        r=train["rows"][j]
        game=r["score"]["learner"]
        if not 1<=tag[2]<=game:
            raise ValueError("Unpaid lesson")
        meta[tag]=dict(tag=list(tag),release=train["cards"][j]["id"],game_returns=game,short=game<=4)
        refs[tag].append((x,g,tag))
    for k,v in meta.items():
        v["count"]=len(refs[k])
    return s,pre,post,refs,meta


def seal():
    s,_,_,_,pool=bank_info()
    first=_read(origin.PLAN); proof=_read(RESCUES)["cases"]
    cases=[dict(id=c["id"],index=c["index"]-1, card=first["assessment"][c["index"]-1]) for c in proof]
    if tuple(c["id"] for c in cases)!=IDS or any(c["card"]["id"]!=c["id"] for c in cases):
        raise ValueError("Postselection is confined to two physically witnessed first-arrival changes")
    paths=[origin.PLAN,RESCUES,*SOURCES.values(),*(weights(p) for p in SOURCES.values()),
           *(origin.ROOT/(k+".json.gz") for k in SOURCES)]
    d=dict(sources={str(p):_hash(p) for p in paths},serial=s,cases=cases,donors=list(pool.values()),
           design="These are the two postselected same-arrival first-offer rescues, not the 49. Before reading ancestry, the donor pools"
                  " contain all untruncated paid groups from the actual 48 ordinary games with 1–4 returns (short) and ≥5 (long)."
                  " Trace each archived decision exactly. Only short groups in selected ordinary candidate ancestry before actual"
                  " impact are eligible for a small postselected diagnostic. Take the first three distinct such tags in causal"
                  " choice order. Match equal fragments, opening/continuation phase, recency and public optical state to long"
                  " groups. Keep both arrivals in the denominator even if no such donor. Compare short, long and eviction alone"
                  " on the exact actual same ball up to first paid return and actual far legal answer. Save complete commands."
                  " This is not a prospective test; downstream volley lengths are not the outcome.")
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=d:
        raise ValueError("Do not alter the postselection or the independent donor pools")
    _write(PLAN,d)


def check():
    d=_read(PLAN)
    if any(_hash(Path(p))!=s for p,s in d["sources"].items()):
        raise ValueError("TT180 source changed")
    return d


class Court:
    def __init__(self,cards):
        self.ready=np.asarray(_read(mpc.BANK.with_suffix(".json"))["ready"])
        with np.load(mpc.BANK) as f:
            self.raw=mpc.DeepField(f,"local")
        self.a=mpc.arena(); self.cam,self.rig,*self.limits=mpc.resources(self.a)
        rank=season.fresh.shot.Coverage(_read(season.fresh.RISK))
        with patch.object(mpc,"Fragments",lambda f,e:course.Carried(f,e,practice=[course.PRACTICE],held={c["id"] for c in cards})):
            self.actor=ContinuePlayer(mpc.BANK,self.raw,coverage=rank,variant="elastic",budget=28)

    def close(self):
        self.actor.close(); self.cam.renderer._gl_context.make_current();self.cam.close(); self.a.close()

    def play(self, card, shot, bank, serial, *, old=None, watch=(), full=False):
        m,a=self.actor,self.a
        m.priors.online.clear();m.priors.online.extend(bank);m.serial=serial
        if m.priors.digest()!=BASIC.bank_model(bank,serial).priors.digest():
            raise ValueError("Exam loaded a different bank")
        implementation=a.exchange; ordinary=m.search; tracer=Lineage(m,"diagnostic",serial)
        def limit(u,f):
            b,r,done,cap,info=implementation(u,f)
            return b,r,done,cap or (not full and a.rival_returns>=2),info
        def observe(t,*v):
            if t not in watch:
                return ordinary(t,*v)
            oldtrace=sys.gettrace()
            try:
                sys.settrace(tracer.outer);return ordinary(t,*v)
            finally:
                sys.settrace(oldtrace)
        with patch.object(a,"exchange",limit),patch.object(m,"search",observe),patch.object(m.priors,"priors",tracer.retrieval):
            out=mpc.play(a,self.cam,self.rig,*self.limits,self.ready,card,shot,self.raw,m,course.OPTIC,"frozen",240)
        validate(card,out)
        if out["memory"]["before"]!=out["memory"]["after"]:
            raise ValueError("A diagnostic altered the bank")
        if old is not None:
            archived=[v for v in old["events"] if v["time"]<=a.data.time+1e-8]
            if (out["actions"]!=old["actions"][:len(out["actions"])] or digest_json(out["events"])!=digest_json(archived)):
                raise ValueError("Actual replay changed the archived public decision or referee prefix")
        return dict(native=out,trace=tracer.trace,exact_prefix=old is not None)


def roots(trace):
    windows={r["tick"]:r for r in trace}
    result=[]
    for t,window in windows.items():
        if window["selected"] is None:
            continue
        p=window; chain=[];visited=set()
        while p["tick"] not in visited:
            visited.add(p["tick"])
            steps=lineage(p["selected"],p); chain.extend(steps); tail=steps[-1]
            if tail["kind"]!="warm" or tail["previous_choice_tick"] not in windows:
                break
            p=windows[tail["previous_choice_tick"]]
        tags=[literal_eval(v["tag"]) for v in tail.get("prior",{}).get("matches",[])]
        result.append(dict(tick=t,selected=window["chosen_source"],root=tail["kind"], tags=tags))
    return result


def trace():
    p=check(); serial,pre,post,refs,meta=bank_info(); source={k:_read(origin.ROOT/(k+".json.gz")) for k in SOURCES}
    ready=_read(mpc.BANK.with_suffix(".json"))["ready"]
    d=_read(TRACE) if TRACE.exists() else dict(protocol=_hash(PLAN),cases=[],complete=False)
    if d["protocol"]!=_hash(PLAN):
        raise ValueError("Changed fixed candidate trace")
    with enabled(),mpc.centered(ready):
        lab=Court([x["card"] for x in p["cases"]]);
        try:
            for x in p["cases"][len(d["cases"]):]:
                i=x["index"]; r={k:source[k]["rows"][i] for k in SOURCES}; shot=r["before"]["shot"]
                if not incoming(r["before"],r["after"]) or r["before"]["score"]["learner"]!=0 or r["after"]["score"]["learner"]<1:
                    raise ValueError("Wrong postselected matched rescue")
                arms={}
                for k,b in (("before",pre),("after",post)):
                    wrist=r[k]["placements"]["delivered"][0]["near_contact"]
                    watch={j["tick"] for j in r[k]["searches"] if wrist is not None and j["tick"]<=wrist["step"]}
                    arms[k]=lab.play(x["card"],shot,b,serial[k],old=r[k],watch=watch)
                    arms[k]["roots"]=roots(arms[k]["trace"])
                pool=[]
                for a in arms["after"]["roots"]:
                    for t in a["tags"]:
                        if t in meta and meta[t]["short"] and t not in pool:
                            pool.append(t)
                d["cases"].append(dict(x,arms=arms,chosen=pool[:3]));_write(TRACE,d)
                print(x["id"],arms["after"]["roots"],"short",pool[:3],flush=True)
            d["complete"]=True;_write(TRACE,d)
        finally:
            lab.close()


def matched(short,refs,pool):
    long=sorted(t for t in pool if not pool[t]["short"])
    states={t:np.mean([r[0] for r in v],axis=0) for t,v in refs.items()}
    def cost(a,b):
        if len(refs[a])!=len(refs[b]) or (a[2]==1)!=(b[2]==1):
            return np.inf
        return abs(a[1]-b[1])*.12+float(np.linalg.norm((states[a]-states[b])[:6])) + .10*abs(np.log(a[2]/b[2]))
    matrix=[[cost(a,b) for b in long] for a in short]
    ii,jj=linear_sum_assignment(matrix)
    if len(ii)!=len(short):
        raise ValueError("Incomplete matched long-game control")
    return [long[j] for j in jj]


def offer(r):
    p=r["placements"]["delivered"]
    return bool(p and p[0]["near_landed"]),bool(len(p)>1 and p[1]["far_contact"] and p[1]["near_bounce"])


def branches():
    p=check(); trace_doc=_read(TRACE)
    if not trace_doc["complete"]:
        raise ValueError("Incomplete preregistered two-case trace")
    serial,pre,post,refs,pool=bank_info()
    initial=_read(origin.PLAN)
    # TT180's all-research exclusion exhausts the measured pool. Use a
    # distinct ordinary deck disjoint from the actual measured ancestors,
    # the instructed motor bank, and all 32 TT180 assessment rows.
    excluded={c["id"] for pth in SOURCES.values() for c in _read(pth)["cards"]}
    excluded|={c["id"] for c in initial["assessment"]}
    for pth in (mpc.BANK,course.PRACTICE):
        excluded|={c["card"]["id"] for c in _read(pth.with_suffix(".json"))["practice"]}
    for pth,role in ((Path("artifacts/tt107_continued_interception/protocol.json"),"practice"),
                     (Path("artifacts/tt46_season/schedule.json"),"practice"),
                     (Path("artifacts/tt42/direct-course.json"),"practice"),
                     (origin.retention.course.previous.PLAN,"assessment")):
        excluded|={c["id"] for c in _read(pth)[role]}
    cards=sorted({s["id"] for s in opening_candidates(mpc.measured_launches(FEEDS))}-excluded)
    rng=np.random.default_rng(1929031)
    fresh=[dict(ordinary_card(int(v),"full",j,int(rng.integers(1,2**30))),profile="reach",opening="random",
                reply_seed=int(rng.integers(1,2**30))) for j,v in enumerate(rng.choice(cards,6,replace=False))]
    methods=[]
    for row in trace_doc["cases"]:
        short=[tuple(t) for t in row["chosen"]]
        if not short:
            methods.append(dict(id=row["id"],eligible=False,reason="No actually selected short-game ancestry"));continue
        try:
            long=matched(short,refs,pool)
        except ValueError:
            methods.append(dict(id=row["id"],eligible=False,reason="No exact size and opening-phase controls"));continue
        banks={};amount=sum(len(refs[t]) for t in short)
        for k,picks in zip(NAMES,([],short,long),strict=True):
            data=pre[amount:]+[r for tag in sorted(picks) for r in refs[tag]]
            pth=ROOT/f"{row['id']}-{k}.npz"
            model=BASIC.bank_model(data,serial["before"])
            banks[k]=dict(tags=picks,sha256=course.save(model,pth),memory=model.priors.digest())
        methods.append(dict(id=row["id"],eligible=True,first_evicted_slots=amount,banks=banks))
    doc=dict(trace=_hash(TRACE),design=_hash(PLAN),methods=methods,fresh=fresh,exclude=sorted(excluded),feeds=_hash(FEEDS),
             rule="At most three retrieval-proven short-game groups. Delete the same oldest prefix of the pre-bank in all three"
                  " variants, and append the exact same paid-path storage dose in short and matched long. The frozen inputs are"
                  " unchanged except for these groups. On the first offer, count actual own pay and actual answer. New complete"
                  " games open only for a genuinely answered short-boosted first offer that both controls miss. Hold that bank"
                  " fixed and use the above six unfiltered unknown draws; include both stock and long controls.")
    # Array tags serialize as lists, not Python tuples.
    import json
    doc=json.loads(json.dumps(doc))
    if METHOD.exists() and _read(METHOD)!=doc:
        raise ValueError("The first-offer plans changed across reruns")
    _write(METHOD,doc)
    return doc


def variant(m,k):
    bank=ROOT/f"{m['id']}-{k}.npz"
    if m["banks"][k]["sha256"]!=_hash(bank):
        raise ValueError("The small learned bank changed")
    from .tt116_validate_memory import read_bank
    with np.load(bank) as f:
        return read_bank(f),int(f["serial"])


def mechanism():
    spec=branches(); d=_read(OUT) if OUT.exists() else dict(protocol=_hash(METHOD),rows=[],complete=False)
    if d["protocol"]!=_hash(METHOD):
        raise ValueError("Changed source lesson")
    t=_read(TRACE); ready=_read(mpc.BANK.with_suffix(".json"))["ready"]
    with enabled(),mpc.centered(ready):
        lab=Court([v["card"] for v in t["cases"]])
        try:
            for m,z in zip(spec["methods"][len(d["rows"]):],t["cases"][len(d["rows"]):],strict=True):
                q=dict(id=m["id"],qualified=False,**{k:v for k,v in m.items() if k!="id"})
                if m["eligible"]:
                    orig=z["arms"]["before"]["native"]
                    arms={k:lab.play(z["card"],orig["shot"],*variant(m,k))["native"] for k in NAMES}
                    same={k:incoming(orig,r) for k,r in arms.items()}
                    scores={k:offer(r) for k,r in arms.items()}
                    q.update(arms=arms,same=same,scores=scores,qualified=all(same.values()) and all(scores["short"])
                             and not scores["evict"][0] and not scores["long"][0])
                    print(m["id"],same,scores,"qualified",q["qualified"],flush=True)
                d["rows"].append(q);_write(OUT,d)
            d["complete"]=True;_write(OUT,d)
        finally:
            lab.close()


def held():
    p=_read(METHOD); q=_read(OUT)
    if not q["complete"] or _hash(METHOD)!=q["protocol"]:
        raise ValueError("Need complete exact diagnostic")
    found=next((v for v in q["rows"] if v["qualified"]),None)
    if found is None:
        print("No short-specific first-offer rescue and answer; do not open fresh games",flush=True);return
    case=next(v for v in _read(PLAN)["cases"] if v["id"]==found["id"])
    proof=ROOT/"short-cad.json"
    if not proof.exists():
        from .tt41_shallow_grip import GripClearance
        from .tt69_clamp_school import verify
        ready=_read(mpc.BANK.with_suffix(".json"))["ready"]; r=found["arms"]["short"]
        with enabled(),mpc.centered(ready):
            a=mpc.arena(width=64,height=48,detail="cad")
            try:
                safety=verify(a,case["card"],r["shot"],dict(r,controls=r["actions"]),GripClearance(a.model,stock=True))
            finally:
                a.close()
        _write(proof,dict(id=found["id"],mechanism=_hash(OUT),clearance=safety,paid_answer=offer(r),events=digest_json(r["events"])))
    report=_read(proof)
    if report["mechanism"]!=_hash(OUT) or report["clearance"]["penetration_samples"]:
        raise ValueError("The new same-arrival branch requires a valid independent CAD replay")
    if _hash(FEEDS)!=p["feeds"]:
        raise ValueError("Changed independent launch feeds")
    d=_read(HELD) if HELD.exists() else dict(protocol=_hash(METHOD),agreed=_hash(OUT),id=found["id"],rows=[],complete=False)
    if d["protocol"]!=_hash(METHOD) or d["agreed"]!=_hash(OUT):
        raise ValueError("Changed all-run holdout bank")
    launch=mpc.measured_launches(FEEDS); ready=_read(mpc.BANK.with_suffix(".json"))["ready"]
    with enabled(),mpc.centered(ready):
        lab=Court(p["fresh"])
        try:
            for c in p["fresh"][len(d["rows"]):]:
                a={k:lab.play(c,launch[c["id"]],*v,full=True)["native"] for k,v in
                   {"stock":(load_rows(SOURCES["before"]),393),**{k:variant(found,k) for k in NAMES[1:]}}.items()}
                d["rows"].append(dict(card=c,arms=a));_write(HELD,d)
            d["complete"]=True;_write(HELD,d)
        finally:
            lab.close()


def report():
    d=_read(OUT); trace_doc=_read(TRACE); inputs=_read(METHOD)
    if not d["complete"] or d["protocol"]!=_hash(METHOD):
        raise ValueError("Wrong physical evidence for mechanism")
    _,pre,_,refs,meta=bank_info(); result=[]
    for row,z,m in zip(d["rows"],trace_doc["cases"],inputs["methods"],strict=True):
        v=dict(id=row["id"],tested=row["eligible"],qualifies=row["qualified"])
        v["postselected_short_tags"]=z["chosen"]
        if row["eligible"]:
            base=pre[row["first_evicted_slots"]:]
            for name in NAMES:
                motor,_=variant(m,name); picks=sorted(tuple(t) for t in m["banks"][name]["tags"])
                expected=base+[r for t in picks for r in refs[t]]
                if not all(identical(a,b) for a,b in zip(motor,expected,strict=True)):
                    raise ValueError("The counterfactual changed a nonselected row")
            a,b,c=[row["arms"][k] for k in NAMES]
            orig=z["arms"]["before"]["native"]; new=z["arms"]["after"]["native"]
            delta=lambda x,y:next((i for i,(u,v) in enumerate(zip(x["actions"],y["actions"])) if u!=v),None)
            v.update(same_first=row["same"],results=row["scores"],
                first_changed_tick_from_pre={k:delta(orig,r) for k,r in row["arms"].items()},
                short_first_changed_tick_from_after=delta(new,b),
                exactly_reproduces_after_contact=b["placements"]["delivered"][0]["near_contact"]==
                    new["placements"]["delivered"][0]["near_contact"],
                dose=row["first_evicted_slots"],donor={k:[meta[tuple(t)] for t in m["banks"][k]["tags"]] for k in NAMES[1:]})
        else:
            v["why"]=row["reason"]
        result.append(v)
    summary=dict(source=_hash(OUT),mechanism=result,rescues=sum(v["qualifies"] for v in result),historical_failures=len(result))
    if HELD.exists():
        h=_read(HELD); scores={k:[r["arms"][k]["score"]["learner"] for r in h["rows"]] for k in ("stock","short","long")}
        summary["fresh"]=dict(source=_hash(HELD),complete=h["complete"],games=len(h["rows"]),scores=scores,
            totals={k:sum(v) for k,v in scores.items()},same_incoming={k:matched_subset([r["arms"][k] for r in h["rows"]],
                [r["arms"]["short"] for r in h["rows"]]) for k in ("stock","long")},
            same_commands_and_referee_as_stock={k:sum(all(digest_json(r["arms"][k][j])==
                digest_json(r["arms"]["stock"][j]) for j in ("actions","events")) for r in h["rows"])
                for k in ("short","long")})
    _write(ROOT/"report.json",summary)
    print("TT192",summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","trace","branches","mechanism","held","report"))
    globals()[p.parse_args().stage]()
