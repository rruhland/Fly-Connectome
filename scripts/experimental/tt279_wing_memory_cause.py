"""Disentangle new rewarded entries from eviction on two exact TT275 opening rescues."""
from argparse import ArgumentParser, Namespace
from collections import Counter, deque, defaultdict
from pathlib import Path
from types import SimpleNamespace
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import tt275_wing_exposure as lesson, tt260_reachable_transfer as validator
from . import tt153_memory_trace as history
from .tt29_endurance import audit
from .tt116_validate_memory import read_bank
from .tt49_cumulative_memory import identical, load_rows
from .tt153_memory_factorial import signature
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt279_wing_memory_cause")
PLAN=ROOT/"protocol.json"
SUMMARY=ROOT/"factorization.json"
BASE,TRAINED=lesson.SOURCE,lesson.OUT
KNOWN={"before":lesson.ROOT/"before-probe.json.gz","after":lesson.ROOT/"after-probe.json.gz"}
TRAIN_CASES=(8129,3361)
PROBE_CAP,FOLLOW=2,3
EVAL=validator.LEARNER
MP=EVAL.course.mpc
VARIANTS=("append","evict")
STEPS=(12,24,36)


def bank(x):
    return x.with_suffix("").with_suffix(".npz")


def frozen(rows, serial):
    q=MP.Fragments.__new__(MP.Fragments)
    q.online=deque(rows,maxlen=max(1,len(rows)))
    return SimpleNamespace(priors=q,serial=serial)


def split():
    initial,final=(load_rows(x) for x in (BASE,TRAINED))
    doc=_read(TRAINED)
    with np.load(bank(BASE)) as old, np.load(bank(TRAINED)) as new:
        s0,s1=int(old["serial"]),int(new["serial"])
    amount=sum(r["planner"].get("credited_fragments",0) for r in doc["rows"])
    if (s1-s0!=40 or len(doc["rows"])!=40 or doc["carry_sha256"]!=_hash(BASE)
            or not 0<amount<768 or len(initial)!=768 or len(final)!=768
            or not all(identical(a,b) for a,b in zip(initial[amount:],final[:-amount],strict=True))
            or any(t[0]!="live" or not s0<t[1]<=s1 for x,g,t in final[-amount:])):
        raise ValueError("Actual TT275 motor membership is not one verified append and FIFO eviction")
    return initial,final,amount,s0,s1


def source_record(name, ident):
    d=_read(KNOWN[name])
    return next((c,r) for c,r in zip(d["cards"],d["rows"],strict=True) if c["id"]==ident)


def incoming(r):
    return validator.fingerprint(r["placements"]["delivered"][0])


def first_diff(a,b):
    return next((i for i,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y), None)


def membership(name, rows, serial, parent="counterfactual"):
    path=ROOT/(name+"-bank.json")
    st=frozen(rows,serial)
    h=EVAL.course.save(st,bank(path))
    info=dict(cards=[],rows=[dict(memory=dict(after=st.priors.digest()))],
              serial=serial, checkpoint_sha256=h,parent=parent)
    if path.exists() and _read(path)!=info:
        raise ValueError("Same measured bank name reused for another membership")
    _write(path,info)
    return path,info


def seal():
    ROOT.mkdir(exist_ok=True,parents=True)
    old,new,n,s0,s1=split()
    manifest={}
    for stage,values in zip(VARIANTS,(old+new[-n:],new[:-n]),strict=True):
        path,rec=membership(stage,values,s1)
        manifest[stage]=dict(source=str(path),sha256=_hash(path),**{k:rec[k] for k in ("serial","checkpoint_sha256")})
    cases=[]
    audit_cases=[]
    for i in TRAIN_CASES:
        ca,a=source_record("before",i)
        cb,b=source_record("after",i)
        fork=first_diff(a,b)
        if (ca!=cb or a["shot"]!=b["shot"] or incoming(a)!=incoming(b) or not 0<=fork
                or a["placements"]["delivered"][0]["near_landed"]
                or not b["placements"]["delivered"][0]["near_landed"]):
            raise ValueError("The two distinct held actual opening conversions did not verify")
        cases.append(ca)
        audit_cases.append(dict(id=i,first_action_difference=fork,matched_signature=incoming(a),
                                before=a["tt243"]["event_sha256"],after=b["tt243"]["event_sha256"]))
    files=(*KNOWN.values(), BASE,TRAINED,bank(BASE),bank(TRAINED),lesson.PLAN,lesson.DESIGN,lesson.FEEDS,
           Path(lesson.FAR.__file__).resolve().relative_to(Path.cwd()),lesson.FAR.ATLAS,lesson.FAR.ROUTES,
           Path(__file__).resolve().relative_to(Path.cwd()))
    p=dict(assessment=cases,recovered_membership=dict(removed=n,retained=len(new)-n,inserted=n,
                                                       begin_serial=s0,end_serial=s1),
           audit_cases=audit_cases, frozen_controls={"before":PROBE_CAP,"after":PROBE_CAP},
           intervention={"append_capacity":len(old)+n,"evict_capacity":len(new)-n,
                         "cap":FOLLOW,"sources":manifest},
           pinned={str(f):_hash(f) for f in files},
           scope="Learn neither on the two opening diagnoses nor elsewhere in this experiment. "
                 "Resolve the first issued branch and all relevant prepared/accepted candidate ancestry from "
                 "the original unchanged public policy and bit-identical chronological command tapes. Then "
                 "test exact all-new-rows add-only and exact displaced-old-rows evict-only independently "
                 "on both same physical arrivals. No native evaluator variables modify commands. Cap "
                 "counterfactual episodes at three alternating returns to give an actual reply a chance. "
                 "These two postselected favorable diagnoses are not transferable practice gains. "
                 "Open sparse retention only as a separate bounded record motivated by realized outcomes.")
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError("Changed TT279 causal scope")
    _write(PLAN,p)
    print("TT279 verified membership",n,len(new)-n,s0,s1,"forks",[(d["id"],d["first_action_difference"]) for d in audit_cases],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p["pinned"].items()):
        raise ValueError("Changed original training chronology, program, or court")
    for d in p["intervention"]["sources"].values():
        path=Path(d["source"])
        if _hash(path)!=d["sha256"] or _hash(bank(path))!=d["checkpoint_sha256"]:
            raise ValueError("Changed counterfactual membership")
    return p


class Trace(history.Lineage):
    """Inspect stock function locals only, never substitute their values."""
    def __init__(self,actor,s0):
        super().__init__(actor,"tt279",s0)
        for matches in self.labels.values():
            for r in matches:
                _,seq,t=actor.priors.online[r["slot"]]
                r["tag_values"]=list(t)
                r["population"]="TT275-earned" if t[0]=="live" and t[1]>s0 else "earlier"
        self.public_query=None
        self.accepted_trace=[]

    def retrieval(self,x,q,ref,limit):
        self.public_query=dict(estimate=x.tolist(),encoders=q.tolist(),reference=ref.tolist(),
                               key=MP.query(x,q,ref).tolist())
        return super().retrieval(x,q,ref,limit)

    def on_event(self,frame,event,arg):
        ans=super().on_event(frame,event,arg)
        if event=="return":
            env=frame.f_locals
            result=self.trace[-1]
            n=env.get("note",{})
            if n.get("prepare") is not None:
                if result["selected"] is not None or "chosen" not in env:
                    raise ValueError("Ambiguous actual preparatory branch")
                ix=int(env["chosen"])
                result["selected"]=ix
                result["chosen_source"]=n["prepare"]
            result["public"]=self.public_query
            result["lineage"]=history.lineage(result["selected"],result)
            result["robust"]=n.get("robust")
        return ans


def exact_controls(r,legacy):
    return (r["actions"]==legacy["actions"]
            and digest_json(r["events"])==digest_json(legacy["events"])
            and digest_json(r["score"])==digest_json(legacy["score"]))


def issued_summary(r):
    offers=r["placements"]["delivered"]
    f=offers[0]
    return dict(own=r["score"]["learner"],far=r["score"]["opponent"],actual_touch=bool(f["near_contact"]),
                paid=bool(f["near_landed"]),answered=bool(f["near_landed"] and len(offers)>1),
                endpoint=r["events"][-1]["kind"],controls=len(r["actions"]),
                cpu_s=r["runtime_cpu_s"],fingerprint=incoming(r))


def run_role(role,source=None,plan=None,capacity=None,cap=None,out=None,trace=True):
    p=checked()
    path=out or ROOT/(role+".json.gz")
    manifest=plan or PLAN
    if source is None:
        source={"before":BASE,"after":TRAINED,**{k:Path(d["source"]) for k,d in p["intervention"]["sources"].items()}}[role]
    if capacity is None:
        capacity={"append":p["intervention"]["append_capacity"],"evict":p["intervention"]["evict_capacity"]}.get(role,768)
    cap=cap or (PROBE_CAP if role in KNOWN else FOLLOW)
    ordinary=MP.play
    restore=EVAL.course.resume

    def resize(model,weight,d):
        if weight==bank(source):
            model.priors.online=deque(maxlen=capacity)
        return restore(model,weight,d)

    def instrument(*a,**k):
        c=a[7]
        m=a[10]
        if trace:
            examiner=Trace(m,p["recovered_membership"]["begin_serial"])
            old=m.search
            def inspect(t,*v):
                current=sys.gettrace()
                try:
                    sys.settrace(examiner.outer)
                    return old(t,*v)
                finally:
                    sys.settrace(current)
            with patch.object(m,"search",inspect), patch.object(m.priors,"priors",examiner.retrieval):
                r=ordinary(*a,**k)
            r["tt279_trace"]=examiner.trace
        else:
            r=ordinary(*a,**k)
        # Old controls: exact programs, not newly inferred explanatory successes.
        expected=source_record("before",c["id"])[1] if c["id"] in TRAIN_CASES else None
        if expected is not None and incoming(r)!=incoming(expected):
            raise ValueError("Counterfactual changed the actual incoming")
        if role in KNOWN and not exact_controls(r,source_record(role,c["id"])[1]):
            actual=source_record(role,c["id"])[1]
            raise ValueError(f"Read-only ancestry diverged for {role} {c['id']}, first diff {first_diff(r,actual)}, "
                             f"lengths {len(r['actions'])}/{len(actual['actions'])}, "
                             f"event equality {digest_json(r['events'])==digest_json(actual['events'])}")
        if r["memory"]["before"]!=r["memory"]["after"] or r["memory"]["after"]["rows"]!=capacity:
            raise ValueError("Counterfactual memory wasn't held fixed at its assigned capacity")
        print("TT279",role,c["id"],issued_summary(r),flush=True)
        return r

    count=len(_read(manifest)["assessment"])
    if path.exists() and len(_read(path)["rows"])==count:
        return
    args=Namespace(n=count,mode="frozen",deck="assessment",cap=cap,
                   feeds=lesson.FEEDS,resume=path.exists())
    with (patch.object(validator,"opp",lesson.FAR), patch.object(lesson.GAME,"full",lesson.FAR),
          patch.object(lesson.GAME,"validate_row",validator.validate_row),
          patch.object(MP,"play",instrument),patch.object(EVAL.course,"resume",resize)):
        lesson.GAME.evaluate(args,source,manifest,path)


def source_population(holding, all_roots):
    found=defaultdict(list)
    for tick,r in holding:
        seq=r.get("lineage",[])
        chain=seq[-1] if seq else {}
        if chain.get("kind")=="retrieval":
            for candidate in chain["prior"]["matches"]:
                pop=candidate["population"]
                found[pop].append(dict(tick=tick,source=r["chosen_source"],tag=candidate["tag_values"],
                                       key_sha256=chain["prior"]["sha256"],slot=candidate["slot"]))
    return dict(found)


def report():
    p=checked()
    stores={}
    for k in (*KNOWN,*VARIANTS):
        o=_read(ROOT/(k+".json.gz"))
        if o["cards"]!=p["assessment"] or len(o["rows"])!=len(p["assessment"]):
            raise ValueError("Incomplete factorization")
        stores[k]=o["rows"]
    output=[]
    new_doc=_read(TRAINED)
    start=p["recovered_membership"]["begin_serial"]
    game={start+i+1:(c,r) for i,(c,r) in enumerate(zip(new_doc["cards"],new_doc["rows"],strict=True))}
    for i,c in enumerate(p["assessment"]):
        rolls={name:values[i] for name,values in stores.items()}
        delta=first_diff(rolls["before"],rolls["after"])
        result=dict(id=c["id"],first_action_difference=delta,mode={})
        for role,r in rolls.items():
            impact=r["placements"]["delivered"][0]["near_contact"]
            maximum=round(impact["time"]*60+1) if impact else len(r["actions"])
            chosen=[(x["tick"],x) for x in r["tt279_trace"] if x["tick"]<=maximum and x["lineage"]]
            chosen=source_population(chosen, None)
            for v in chosen.get("TT275-earned",[]):
                _,s,j=v["tag"]
                c0,r0=game[s]
                v["earned_release"]=c0["id"]
                v["earned_return"]=j
                v["prior_legal_returns"]=r0["score"]["learner"]
            sequences=issued_summary(r)
            sequences.update(selection=chosen,first_actions_vs_before=first_diff(rolls["before"],r),
                             search_counts_before_touch=len([x for x in r["tt279_trace"] if x["tick"]<=maximum]))
            result["mode"][role]=sequences
        output.append(result)
    _write(SUMMARY,dict(protocol=_hash(PLAN),pair=output))
    for r in output:
        print("TT279",r["id"],"fork",r["first_action_difference"],
              [(k,x["paid"],x["answered"],x["selection"]) for k,x in r["mode"].items()],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","all","report",*KNOWN,*VARIANTS))
    a=p.parse_args()
    if a.stage=="all":
        for k in (*KNOWN,*VARIANTS):
            run_role(k)
        report()
    elif a.stage in (*KNOWN,*VARIANTS):
        run_role(a.stage)
    else:
        globals()[a.stage]()
