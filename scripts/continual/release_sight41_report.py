"""CL2041. Offline recognition, unresolved support, and earlier timing audit."""
from time import process_time
import json
import sys
import numpy as np
from . import release_sight41_fit as fit
from .release_sight41_fit import archive,learner,scene,POSITIVE,ROOT

METHODS = ("strict","paired","cross","arc","withdraw","motion","appearance_side","appearance_wrist",
           "paired_learned","learned","consistency")


def elapsed(record):
    q = np.asarray(record["observed_pitch"])
    ids = np.flatnonzero(abs(q).max(axis=1)>=.5)
    if not record["active"] or not len(ids):
        return None
    return (int(ids[0])-record["start"])/30.


def fits(time,delay,deadline):
    # Compare absolute read indices. Adding independently rounded thirds
    # of a tenth could classify a change at 0.200 s as strictly earlier.
    return (round(30.*time)+round(30.*delay))/30.<deadline


def calibration():
    data = []
    for i in range(scene.N):
        record = scene.setup.delivery.read(scene.setup.path(i,"mjpg"))
        history = record["histories"]["prior"]
        assert history[0]["row"]==0
        times = []
        for h in history:
            r = record["rows"][h["row"]]
            t = elapsed(r)
            hits = r["hits"]
            times.append(dict(delay=t,start=r["start"],active=r["active"],
                              observed=bool(t is not None and hits and fits(r["start"]/30.,t,hits[0][3]))))
        data.append(times)
    return data


def models():
    source = archive.load(fit.FILE)["models"]
    return {key:learner.Readout(data["spec"]) for key,data in source.items()}


def observe(trial,readouts):
    trace = learner.Evidence(readouts["both"])
    first = {name:None for name in METHODS}
    measurements = []
    for j,r in enumerate(trial["rows"]):
        e = r["evidence"]
        result = trace.update(e)
        flags = dict(r["flags"],motion=learner.candidate(e),**result)
        scores = {}
        for key in ("side","wrist"):
            y = readouts[key].score(e)
            scores[key] = y
            flags["appearance_"+key] = y is not None and y>readouts[key].threshold
        for key in METHODS:
            if flags[key] and first[key] is None:
                first[key] = j
        measurements.append(dict(result,**scores))
    return dict(first=first,calls=measurements)


def review(group,readouts,reference):
    outcomes = {k:observe(v,readouts) for k,v in group["trials"].items()}
    if group["different"] is not None:
        count = scene.common(group["trials"]["drop"],group["trials"]["line"])
        assert count==group["different"]
        assert outcomes["drop"]["calls"][:count]==outcomes["line"]["calls"][:count]
        for key in METHODS:
            d,l = (outcomes[label]["first"][key] for label in ("drop","line"))
            if (d is not None and d<count) or (l is not None and l<count):
                assert d==l
    record = {}
    for key,r in group["trials"].items():
        deadline = r["first"]
        if key in POSITIVE:
            assert deadline is not None
        times = {k:(None if v is None else r["rows"][v]["time"]) for k,v in outcomes[key]["first"].items()}
        record[key] = dict(label=key,deadline=deadline,at=times,**outcomes[key])
    observed = group["trials"]["drop"]["rows"]
    same = group["different"]
    pierce = None if same is None or same>=len(observed) else observed[same]["time"]
    return dict(i=group["i"],earlier=reference,different=same,observable=pierce,record=record)


def quantiles(values):
    return np.quantile(values,[.1,.5,.9]) if values else None


def summary(rows,key,selection):
    ts = [(group,r) for group in rows for name,r in group["record"].items() if name in selection]
    active = [(g,r,r["at"][key]) for g,r in ts if r["at"][key] is not None]
    delays = [t for _,_,t in active]
    out = dict(n=len(ts),observed=len(active),miss=len(ts)-len(active),
               lag_ms=quantiles([1000.*v for v in delays]))
    if not ts:
        return out
    if set(selection)<=set(POSITIVE):
        lead = [r["deadline"]-t for _,r,t in active]
        out.update(timely=sum(t>0. for t in lead),late=sum(t<=0. for t in lead),
                   lead_ms=quantiles([1000.*t for t in lead]),
                   ms33_67_100=[sum(t>=v for t in lead) for v in (.033,.067,.100)],
                   read1_2_3=[sum(fits(t,v/30.,r["deadline"]) for _,r,t in active) for v in (1,2,3)])
        if any(g["earlier"] is not None for g,r in ts):
            out["lag_supported"] = sum(g["earlier"] is not None for g,r in ts)
            out["would_fit"] = sum(g["earlier"] is not None and fits(t,g["earlier"],r["deadline"])
                                    for g,r,t in active)
    elif selection==("line",):
        out["identical"] = sum(g["observable"] is None or t<g["observable"] for g,_,t in active)
    return out


def effects(rows,baseline):
    positive = []
    negative = []
    for group in rows:
        for label,r in group["record"].items():
            def win(method):
                time = r["at"][method]
                return time is not None and (label not in POSITIVE or time<r["deadline"])
            delta = int(win("learned"))-int(win(baseline))
            if label in POSITIVE:
                positive.append((group["i"],delta))
            elif label!="line":
                negative.append((group["i"],-delta))
    def paired(pairs):
        total = np.bincount(*zip(*pairs),minlength=len(rows))
        return dict(net=total.sum(),omit_best=total.sum()-total.max(),higher=(total>0.).sum(),
                    lower=(total<0.).sum(),gained=sum(d>0 for _,d in pairs),lost=sum(d<0 for _,d in pairs))
    return dict(timely=paired(positive),rejections=paired(negative))


def analyze(stage):
    start = process_time()
    if fit.LOCK.read_text()!=fit.inputs():
        raise ValueError("Changed input to optical comparison")
    source = fit.cases(stage)
    delays = calibration() if stage=="original" else None
    readouts = models()
    rows = [review(x,readouts,delays[i][0]["delay"] if delays else None) for i,x in enumerate(source)]
    slots = dict(positive=POSITIVE,visible=scene.VISIBLE,hidden=("line",))
    slots.update({k:(k,) for k in source[0]["trials"]})
    data = {k:{n:summary(rows,k,labels) for n,labels in slots.items()} for k in METHODS}
    changes = {k:effects(rows,k) for k in ("paired","cross","arc","withdraw","motion","paired_learned")}
    timings = [r["ms"] for g in source for z in g["trials"].values() for r in z["rows"]]
    relevant = [r["ms"] for g in source for z in g["trials"].values() for r in z["rows"]
                if r["evidence"]["pair"] is not None]
    opportunity = None
    if stage!="develop":
        possible = [g["record"]["drop"]["deadline"]-g["observable"] for g in rows if g["observable"] is not None]
        opportunity = dict(any=sum(t>0. for t in possible),one_read=sum(g["observable"] is not None and fits(g["observable"],1./30.,g["record"]["drop"]["deadline"]) for g in rows),
                           lead_ms=quantiles([1000.*t for t in possible]),
                           matched=sum(g["observable"] is not None and g["earlier"] is not None and
                                       fits(g["observable"],g["earlier"],g["record"]["drop"]["deadline"]) for g in rows) if delays else None)
    for k,v in data.items():
        p = v["positive"]
        print(stage,k,p["timely"],p.get("would_fit"),v["visible"]["observed"],v["hidden"],flush=True)
    metrics = dict(methods=data,changes=changes,disambiguation=opportunity,
                   feature_ms=dict(n=len(timings),mean=np.mean(timings),max=max(timings),
                                   p95=np.percentile(timings,95),paired=quantiles(relevant)))
    archive.save(ROOT/f"{stage}-report.json.gz",dict(rows=rows,metrics=metrics,earlier=delays,
                 cpu=process_time()-start,render=sum(x["cpu"] for x in source)))


def combine():
    data = {}
    totals = dict(readout=archive.load(fit.FILE)["cpu"])
    for stage in scene.STAGES:
        out = archive.load(ROOT/f"{stage}-report.json.gz")
        totals[stage] = out["render"]
        totals[stage+"-report"] = out["cpu"]
        data[stage] = out["metrics"]
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(study="CL2041",cpu=totals,total_cpu=sum(totals.values()),panels=data),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    for name in sys.argv[1:]:
        combine() if name=="summary" else analyze(name)
