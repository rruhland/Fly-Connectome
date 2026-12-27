"""CL1927. Run chronologically on earlier movement evidence and sealed prefixes."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import blade_warning as rule, blade_warning_verify as check
from . import contact_response_score as earlier
from .blade_warning_panel import ROOT, ROLE, LAWS, SLOTS, pair, films, panel, test
from .blade_warning_verify import io, extra

PLAN = ROOT/"WARNING.md"
LOCK = "f6564f74ea00905273e7be48017b3a8aaaf75218c8ac1eaa8ba2aa83653a6fdb"
RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
SEQUENCES = ("constant","speed","constant_first","speed_first")


def observations(files):
    records,holds = {},[]
    for prefix,root in (("development",earlier.panel.PANEL),("same",panel.ROOT),("swap",ROOT)):
        for law in LAWS if prefix!="development" else LAWS[:1]:
            folder = root if prefix=="development" else root/ROLE/law
            for i in (SLOTS if prefix=="swap" else range(24)):
                raw,_ = io.load(folder/f"active-{i}.json.gz",files)
                state = earlier.AUDIT.initial({"idle":raw["idle"],"prefix":raw["prefix"]})["table"]
                public = earlier.public(raw,{"state":state})
                onset = next((t for t in raw["trace"] if t["started"]),None)
                active = onset is not None
                end = next((t["obs"]["now"] for t in raw["trace"] if t["stopped"]),2.)
                hits = raw["contacts"]
                second = hits[1] if len(hits)>1 else None
                truth = dict(active=active,seed=raw["seed"],deadline=end,
                             contact=None if not second else [second["time"],second["speed"]*1000.])
                records[prefix,law,i] = public,truth
    for i in (24,25):
        f,_ = io.load(panel.ROOT/ROLE/LAWS[0]/f"select-{i}.json.gz",files)
        assert not any(t["started"] for t in f["trace"]) and not f["contacts"]
        assert rule.actor.observe(f["trace"],f["detections"]) is None
        holds.append(f["seed"])
    return records,holds


def run(records,variant,sequence,weights,offset):
    series = []
    for i in range(24):
        if i%6==0:
            memory = rule.Memory()
        inner = i%6 in (2,3)
        law = LAWS[int(sequence.startswith("speed"))^int(sequence.endswith("first") and inner)]
        branch = "same" if variant=="swap" and not inner else variant
        public,truth = records[branch,law,i]
        sample = public.prefix
        forecast = memory.estimate(sample,public.ready,offset,weights)
        memory.learn(public.complete,forecast)
        item = dict(i=i,branch=branch,law=law,forecast=forecast,**truth)
        item.update(timely=False,lead=None)
        if truth["contact"] and forecast:
            t,speed = truth["contact"]
            item.update(lead=(t-forecast["now"])*1000.,timely=forecast["now"]<t<truth["deadline"],
                        error={k:v-speed for k,v in forecast["speeds"].items()})
        series.append(item)
    return series


def metrics(rows):
    active = [a for a in rows if a["timely"]]
    out = dict(n=len(rows),usable=len(active),inactive=sum(not r["active"] for r in rows))
    if not active:
        return out
    out.update(median_lead=np.median([a["lead"] for a in active]),
               min_lead=min(a["lead"] for a in active))
    for k in rule.ALARMS:
        values = [a["forecast"]["difference"][k] for a in active]
        out[k] = dict(valid=sum(v is not None for v in values),
                      flags=sum(v is not None and v>rule.LIMIT for v in values))
    errors = np.abs([[a["error"][k] for k in rule.MODELS] for a in active])
    groups = np.array([a["i"]//6 for a in active])
    gain = errors-errors[:,0,None]
    omit = [gain[groups!=g].mean(0) for g in range(4) if np.any(groups!=g)]
    low = np.array([a["contact"][1]<=50 for a in active])
    out["low"] = int(low.sum())
    for k in rule.MODELS:
        j = rule.MODELS.index(k)
        sign = np.array([a["forecast"]["speeds"][k]<=50 for a in active])
        out["speed_"+k] = dict(mae=errors[:,j].mean(),omit_gain=min(v[j] for v in omit) if omit else None,
                                detected=int((sign & low).sum()),false=int((sign & ~low).sum()))
    return out


def separation(rows,slot):
    matched = []
    for k in LAWS:
        a,b = (rows[j][k] for j in ("same","swap"))
        for i in range(slot,24,6):
            if a[i]["timely"] and b[i]["timely"]:
                x,y = [r[i]["forecast"]["difference"]["change"] for r in (a,b)]
                if x is not None and y is not None:
                    matched.append((i//6,y-x))
    g,d = np.asarray(matched).T
    return dict(n=len(d),wins=sum(d>0.),losses=sum(d<0.),mean=np.mean(d),
                omit=[np.mean(d[g!=j]) for j in range(4)])


def summarize(rows):
    result = {}
    for branch,values in rows.items():
        for name,v in values.items():
            at = (3,5) if branch=="development" else (2,4)
            slots = {"first":(0,),"later":tuple(range(1,6)),"change":at,
                     "replacement":at[:1],"restore":at[1:],"repeat":(at[0]+1,),
                     "stable":tuple(i for i in range(1,6) if i not in at)}
            result[branch+"_"+name] = {key:metrics([a for a in v if a["i"]%6 in which])
                                       for key,which in slots.items()}
    result["paired"] = [separation(rows,i) for i in (2,4)]
    return result


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    files = [PLAN,extra.PLAN,extra.RESULT,earlier.OFFSET,Path(__file__),Path(extra.__file__),
             Path(check.__file__),Path(panel.__file__),Path(earlier.__file__),
             *(Path(m.__file__) for m in (rule,rule.actor,rule.rates,rule.actor.motor,
                   rule.actor.blade,rule.actor.low_return,rule.actor.low_return.clock,io,earlier.AUDIT)),
             test.old.fit.fitpath(ROLE)]
    records,holds = observations(files)
    weights = dict(rehearsal=np.asarray(test.old.policy(ROLE)["phaseWeights"]))
    offset = json.loads(earlier.OFFSET.read_bytes())["mean"]
    rows = {b:{k:run(records,b,k,weights,offset) for k in SEQUENCES if b!="development" or k=="constant"}
            for b in ("development","same","swap")}
    io.save(RESULT,dict(rows=rows,holds=holds,pins=films.src.pins(files)))
    io.save(SUMMARY,summarize(rows))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
