"""CL1921. Public-prefix prediction and chronological action choice on verified films."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import contact_response as actor, contact_response_panel as panel
from . import contact_response_verify as verification, recognize_motion_report as history
from . import shaft_clock_score as io, motion_return_score as earlier, rebound_curve
from .contact_response_panel import ROOT, ROLES, LAWS, films, test, pair

PLAN = ROOT/"CHOICE.md"
LOCK = "b2ed13daf086dbe038992725442f40750d50c9bbc6e2418e7ea030ddd0d8d2bd"
OFFSET = ROOT.parent/"cl1910_low_return/constants.json"
RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
RULES = ("material","rehearsal","mixed",*actor.RULES)
AUDIT = earlier.source.old.audit


@dataclass
class Public:
    ready: np.ndarray
    prefix: actor.Evidence | None
    complete: actor.Evidence | None
    lesson: dict | None


def public(film,reference):
    # Refit the table observer using the 60 Ready commands and readings alone.
    state = AUDIT.initial({"idle":film["idle"],"prefix":film["prefix"]})["table"]
    np.testing.assert_array_equal(state,reference["state"])
    ready = state[:24].reshape(3,8)
    trace,views = film["trace"],film["detections"]
    prefix = actor.observe(trace,views)
    complete = actor.observe(trace,views,True)
    if prefix:
        # Independently delete all observations from later reads and strip even
        # the current write. The remainder exposes no labels or motion truth.
        ix = next(j for j,t in enumerate(trace) if t["obs"]["now"]==prefix.req.at)
        short = [{k:t[k] for k in ("encoder","started","stopped","choice","effect","obs")}
                 for t in trace[:ix+1]]
        for j,s in enumerate(short[:-1]):
            s["issued"] = trace[j]["issued"]
        cut = actor.observe(short,[v for v in views if v["gate"]["read"]<=prefix.req.at])
        same(prefix,cut)
    lesson = rebound_curve.lesson(rebound_curve.contacts(views))
    if "lesson" in reference:
        assert lesson==reference["lesson"]
    return Public(ready,prefix,complete,lesson)


def same(a,b):
    if a is None or b is None:
        assert a is b
        return
    assert a.views==b.views and a.reads==b.reads and a.req==b.req
    assert a.age==b.age and a.incoming==b.incoming
    np.testing.assert_array_equal(a.u,b.u)
    np.testing.assert_array_equal(a.q,b.q)


def load(files):
    data,records,holds = {},{},[]
    for panel_name,module in (("prior",earlier.exp),("paired",test),("stress",panel)):
        files.append(module.RESULT)
        for row in pair.read(module.RESULT)["rows"]:
            i = row["i"]
            key = row["panel"] if panel_name=="paired" else panel_name
            records[key,i] = row
            for role in ROLES if panel_name=="paired" else ROLES[:1]:
                if panel_name=="paired":
                    f = test.path(i,role,key)
                elif panel_name=="prior":
                    f = earlier.exp.path(i,role)
                else:
                    f = panel.path(i)
                film,_ = io.load(f,files)
                assert row["seed"]==film["seed"]
                data[key,i,role] = public(film,row[role])
            if panel_name=="paired":
                a,b = (data[key,i,r] for r in ROLES)
                np.testing.assert_array_equal(a.ready,b.ready)
                same(a.prefix,b.prefix)
                if a.prefix:
                    assert row["first_command"] is None or row["first_command"]>=row["start"]+a.prefix.req.index
        for i in (24,25):
            for role in ROLES if panel_name=="paired" else ROLES[:1]:
                if panel_name=="paired":
                    f = test.path(i,role,"constant")
                elif panel_name=="prior":
                    f = earlier.exp.path(i,role)
                else:
                    f = panel.path(i)
                film,_ = io.load(f,files)
                assert actor.observe(film["trace"],film["detections"]) is None
                assert not any(t["started"] for t in film["trace"])
                holds.append([panel_name,role,film["seed"]])
    return data,records,holds


def predict(data,records,key,role,offset):
    result = []
    for i in range(24):
        if i%6==0:
            memory = actor.Memory()
        sample = data[key,i,role]
        forecast = memory.predict(sample.prefix,sample.ready,offset)
        memory.update(sample.complete)
        record = records[key,i][role]
        second = record["hits"][1] if len(record["hits"])>1 else None
        row = dict(i=i,forecast=forecast,active=record["start"] is not None,
                   end=record["deadline"],contact=second,usable=False)
        if second and forecast:
            t,v = second[3],1000.*second[0]
            row.update(lead=1000.*(t-forecast["at"]),usable=forecast["at"]<t<record["deadline"],
                       time_ms={k:1000.*(z-t) for k,z in forecast["times"].items()},
                       error={k:z-v for k,z in forecast["speeds"].items()})
        result.append(row)
    return result


def errors(rows):
    if not rows:
        return {"n":0}
    err = np.abs([[r["error"][k] for k in actor.RULES] for r in rows])
    gains = err-err[:,actor.RULES.index("carry"),None]
    idx = np.array([r["i"]//6 for r in rows])
    omit = [gains[idx!=j].mean(0) for j in range(4) if np.any(idx!=j)]
    a = np.array([r["contact"][0]*1000. for r in rows])
    return dict(n=len(rows),median_lead=np.median([r["lead"] for r in rows]),
                lead_range=[min(r["lead"] for r in rows),max(r["lead"] for r in rows)],
                mae=dict(zip(actor.RULES,err.mean(0),strict=True)),
                omit_gain=dict(zip(actor.RULES,np.min(omit,axis=0),strict=True)) if omit else {},
                clock_mae={k:np.mean([abs(r["time_ms"][k]) for r in rows]) for k in actor.TIMES},
                early={k:sum(r["forecast"]["times"][k]<=r["forecast"]["at"] for r in rows) for k in actor.TIMES},
                threshold={k:int(np.sum((np.array([r["forecast"]["speeds"][k] for r in rows])>50.)!=(a>50.)))
                           for k in actor.RULES})


def stats(rows):
    active = [r for r in rows if r["usable"]]
    return dict(n=len(rows),active=sum(r["active"] for r in rows),
                absent=sum(r["active"] and r["forecast"] is None for r in rows),
                missing=sum(r["contact"] is None for r in rows),
                late=sum(r.get("lead",1)<=0 for r in rows),
                expired=sum(r["contact"] is not None and r["contact"][3]>=r["end"] for r in rows),
                all=errors(active),first=errors([r for r in active if r["i"]%6==0]),
                later=errors([r for r in active if r["i"]%6]),
                by_slot=[errors([r for r in active if r["i"]%6==j]) for j in range(6)])


def choices(data,records,sequence,rule,offset):
    trace = []
    for i,key in enumerate(sequence):
        if i%6==0:
            memory,material = actor.Memory(),rebound_curve.Memory()
        sample = data[key,i,"rehearsal"]  # Identical through the decision.
        forecast = memory.predict(sample.prefix,sample.ready,offset)
        estimate = material.predict()["carry"]
        mixed = (rule=="mixed") if rule in ROLES else actor.decide(rule,forecast,estimate)
        role = ROLES[int(mixed)]
        chosen = data[key,i,role]
        memory.update(chosen.complete)
        material.update(chosen.lesson)
        rec = records[key,i][role]
        trace.append(dict(i=i,j=int(mixed),forecast=forecast,estimate=estimate,n=rec["n"],floor=rec["floor"]))
    return trace


def grade(offers,trace,base):
    s = history.summarize(offers,trace)
    n = np.array([r["n"] for r in trace])
    orig = np.array([r["n"] for r in base])
    change = n-orig
    groups = change.reshape(4,6).sum(1)
    s.update(delta=change,per_group=groups,omit_vs_material=groups.sum()-groups.max(),
             changed=sum(a["j"]!=b["j"] for a,b in zip(trace,base,strict=True)),
             saved=[sum((n>=k)&(orig<k)) for k in (1,2,3)],
             displaced=[sum((n<k)&(orig>=k)) for k in (1,2,3)])
    return s


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    files = [*panel.inputs(),PLAN,OFFSET,history.REPORT,Path(__file__),
             *(Path(m.__file__) for m in (actor,verification,actor.low_return,actor.low_return.clock,
             actor.low_return.arc_credit,actor.motor,actor.blade,rebound_curve,rebound_curve.arc_balance,
             history,AUDIT,io))]
    offset = json.loads(OFFSET.read_bytes())["mean"]
    data,records,holds = load(files)
    evidence = {}
    for key in (*LAWS,"prior","stress"):
        for role in ROLES if key in LAWS else ROLES[:1]:
            evidence[key+"_"+role] = predict(data,records,key,role,offset)
    previous = pair.read(history.REPORT)
    traces,control = {},{}
    for k in history.SERIES:
        sequence = previous["paths"][k]["laws"]
        offers = [records[key,i] for i,key in enumerate(sequence)]
        runs = {r:choices(data,records,sequence,r,offset) for r in RULES}
        base = runs["material"]
        assert [r["j"] for r in base]==[r["j"] for r in previous["paths"][k]["paths"]["carry"]]
        traces[k] = runs
        control[k] = {r:grade(offers,path,base) for r,path in runs.items()}
        assert control[k]["material"]["n"]==previous["report"][k]["carry"]["n"]
    io.save(RESULT,dict(evidence=evidence,traces=traces,holds=holds,pins=films.src.pins(files)))
    io.save(SUMMARY,dict(evidence={k:stats(v) for k,v in evidence.items()},control=control))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
