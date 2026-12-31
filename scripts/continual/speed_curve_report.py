"""CL1981. Count transfer, estimate reliability and replay all-axis motion."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import speed_curve_score as score, rebound_error_report as compare
from . import rebound_motion as motion

ROOT = score.ROOT
LAW = ("nonlinear","dissipative","slow_nonlinear")


def selections(panel):
    labels = [w["group"] for w in panel["worlds"]]
    yield "all",np.arange(len(labels))
    if panel["name"]=="earlier":
        yield "fitted",np.flatnonzero(np.isin(labels,("desk","elastic","delay","damped")))
    elif panel["name"]=="switch":
        yield "shape",np.flatnonzero(np.isin(labels,score.design.SHIFTS[:2]))
    else:
        for name,groups in {"fitted":score.design.FITTED,"law":LAW,
                            "other":("historical","mixed","quick"),
                            "held":("slow_weak","slow_nonlinear"),
                            "weak":("weak",),"constant_lively":("lively",)}.items():
            pick = np.flatnonzero(np.isin(labels,groups))
            if len(pick):
                yield name,pick
        yield "shifted",np.flatnonzero([w["shifted"][0] for w in panel["worlds"]])


def calibration(rows):
    """Estimate today's event from yesterday's optics on the same motions.
    Neither today's true speed nor the resulting error is fed to the learner.
    """
    result = []
    for k in range(2):
        values,measured = [],[]
        count = 0
        for r in rows:
            if not r["active"] or len(r["hits"])<=k:
                continue
            h = r["hits"][k]
            if h[3]>r["end"]/30.+1.e-8:
                continue
            observed = r["reading"]
            if observed is not None:
                t = observed["arcs"][k]
                if t[2]>0:
                    count += 1
                    if abs(t[3]-h[3]-.04)<.035:
                        measured.append([t[0]-h[5],t[1]-h[6],t[2]])
            before = r["before"]
            if not before["count"]:
                continue
            level,slope,lag,trust = r["estimate"]
            flat = score.live.learn.BASE+np.clip(
                before["rhs"][0]/(before["information"][0][0]+score.live.learn.RIDGE[0]),-.23,.23)
            correction = slope*(1.90-h[5])/.60
            estimates = np.clip([level+correction,flat,level-correction],.25,1.)
            values.append([h[5],h[6],slope,trust,*abs(estimates-h[6])])
        entry = dict(contact=k+1,n=len(values),seen=count,matched=len(measured))
        if values:
            x = np.asarray(values)
            entry.update(approach=np.median(x[:,0]).item(),apparent=np.median(x[:,1]).item(),
                         slope=np.mean(x[:,2]).item(),trust=np.mean(x[:,3]).item(),
                         error=np.mean(x[:,4:],axis=0).tolist())
        if measured:
            entry["sensor_mae"] = np.mean(np.abs(measured),axis=0).tolist()[:2]
        result.append(entry)
    return result


def public_errors(rows):
    """Current optical turn compared with prior measurements only."""
    result = []
    for k in range(2):
        records = []
        for r in rows:
            old = r["before"]
            theory = r["estimate"]
            seen = r["reading"]
            if seen is None or not old["count"]:
                continue
            speed,ratio,weight,*_ = seen["arcs"][k]
            if weight<=0:
                continue
            observed = ratio+(.003 if k==0 else -.009)
            flat = score.live.learn.BASE+np.clip(
                old["rhs"][0]/(old["information"][0][0]+score.live.learn.RIDGE[0]),-.23,.23)
            change = theory[1]*(1.90-speed)/.60
            pred = np.clip([theory[0]+change,flat,theory[0]-change],.25,1.)
            records.append(abs(pred-observed))
        result.append(dict(n=len(records),error=np.mean(records,axis=0).tolist() if records else None))
    return result


def compact(games):
    runs = compare.tally(games)
    strict = compare.tally(games,"strict")
    return dict(n=int(runs.size),powers=int(runs.sum()),strict=int(strict.sum()),
                first=int(runs[:,0].sum()),following=int(runs[:,1:].sum()),
                triples=int((runs>=3).sum()),triples50=int((strict>=3).sum()))


def comparisons(games,keys):
    rows = {k:[v[i] for i in keys] for k,v in games.items()}
    flat = {k:[r for group in v for r in group] for k,v in rows.items()}
    metrics = {k:score.stats(v) for k,v in flat.items()}
    fixed = max((k for k in score.FIXED if k in metrics),key=lambda k:metrics[k]["powers"])
    first = rows["curve"]
    against = {k:compare.audit(first,v) for k,v in rows.items() if k!="curve"}
    return dict(indices=keys.tolist(),metrics=metrics,fixed=fixed,against=against,
                estimates=calibration(flat["curve"]),optical=public_errors(flat["curve"]))


def movement(panel):
    p = np.vstack([x["params"] for x in panel["worlds"]])
    roles = ("curve","reset","carry","desk","refit","raw","constant")
    entries = {k:[r for g in panel["games"][k] for r in g] for k in roles if k in panel["games"]}
    tapes = {k:motion.issue(v,p) for k,v in entries.items()}
    out = {}
    n = len(panel["worlds"][0]["params"])
    for label,keys in selections(panel):
        if label not in ("all","fitted","law","weak","shape"):
            continue
        keep = np.repeat(np.isin(np.arange(len(panel["worlds"])),keys),n)
        metrics = {k:motion.summary(tape,keep) for k,tape in tapes.items()}
        for k,v in metrics.items():
            v["limits"] = motion.limits(entries[k],keep)
        against = {}
        for key,b in tapes.items():
            if key=="curve":
                continue
            a = tapes["curve"]
            first,later = entries["curve"],entries[key]
            select = lambda rows:[r for r,yes in zip(rows,keep,strict=True) if yes]
            against[key] = dict(joints=motion.speed_match(a,b,keep),
                                all_axes=compare.timing(select(first),select(later)),
                                timing=motion.altered(a,b,later,keep),
                                changes=[motion.changed_peak(first,later,keep,k) for k in (1,2,3)])
        out[label] = dict(metrics=metrics,against=against)
    return out


def paired(panel,reference):
    by_id = {w["label"]:i for i,w in enumerate(reference["worlds"])}
    ix = [by_id[w["label"]] for w in panel["worlds"]]
    assert [reference["worlds"][i] for i in ix]==panel["worlds"]
    out = {}
    for key,g in panel["games"].items():
        old_key = "carry" if panel["name"]=="earlier" and key=="curve" else key
        initial = [reference["games"][old_key][i] for i in ix]
        if panel["name"]=="earlier" and key!="curve":
            for a,b in zip(initial,g,strict=True):
                for r,s in zip(a,b,strict=True):
                    for k in ("active","command","power","strict","coast","hits","issued","measured"):
                        assert r[k]==s[k],(key,k)
        u,v = (compare.tally(x,"active") for x in (initial,g))
        out[key] = dict(reference=compact(initial),current=compact(g),both=int((u&v).sum()),
                        reference_only=int((u&~v).sum()),current_only=int((~u&v).sum()),
                        joint_powers=[int(compare.tally(x)[u&v].sum()) for x in (initial,g)])
    return out


def report(panel):
    entries = {label:comparisons(panel["games"],ix) for label,ix in selections(panel)}
    groups = np.array([w["group"] for w in panel["worlds"]])
    entries["calibration"] = {
        k:calibration([r for i in np.flatnonzero(groups==k) for r in panel["games"]["curve"][i]])
        for k in sorted(set(groups.tolist()))}
    entries["chronology"] = {k:compare.sections(v) for k,v in panel["games"].items()}
    entries["cpu"] = panel["cpu"]
    return entries


def main():
    t0 = process_time()
    records,paths,arms = {},[],{}
    for name in ("earlier","switch","steady","sparse","images"):
        f = ROOT/f"{name}.json.gz"
        paths.append(f)
        data = compare.read(f)
        assert data["pins"]==score.inputs()
        records[name] = r = report(data)
        arms[name] = movement(data)
        if name=="earlier":
            r["paired"] = paired(data,compare.read(score.live.old.ROOT/"steady.json.gz"))
        elif name=="steady":
            priors = data
        elif name in ("images","sparse"):
            r["paired"] = paired(data,priors)
        print(name,r["all"]["fixed"],r["all"]["metrics"]["curve"]["powers"],
              round(process_time()-t0,2),flush=True)
        del data
    paths.extend([Path(m.__file__) for m in (compare,motion)]+[Path(__file__),ROOT/"CROSSCHECK.md"])
    hashes = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    with (ROOT/"motion.json").open("x") as f:
        json.dump(arms,f,allow_nan=False,indent=1)
    hashes[str(ROOT/"motion.json")] = sha256((ROOT/"motion.json").read_bytes()).hexdigest()
    with (ROOT/"report.json").open("x") as f:
        json.dump(dict(scores=records,pins=hashes,cpu=process_time()-t0),f,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
