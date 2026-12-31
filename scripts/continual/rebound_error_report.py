"""CL1968. Matched motor comparison. Evaluation-only commands and contacts."""
from time import process_time
from hashlib import sha256
import gzip
import json
import numpy as np

from . import rebound_error_score as s


THRESHOLDS = (1,2,3,4,8)


def read(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def describe(rows):
    x = s.stats(rows)
    x.update(coast_max=max(r["coast"] for r in rows),
             coast95=float(np.quantile([r["coast"] for r in rows],.95)),
             updates=sum(r["after"]["count"]>r["before"]["count"] for r in rows),
             memory=sum(r["before"]["count"]>0 for r in rows),
             distinct=len({tuple(r["weights"]) for r in rows}),
             final=float(np.mean([np.linalg.norm(r["command"][-1]) for r in rows])),
             past_stop=sum(r["all_power"]-r["power"] for r in rows),
             end_flat=sum(max(map(abs,r["command"][-1]))==34 for r in rows))
    return x


def tally(games,field="power"):
    return np.array([[x[field] for x in row] for row in games])


def difference(a,b):
    delta = (a-b).sum(axis=1)
    # Descriptive paired bootstrap at the level of whole histories.
    rng = np.random.default_rng(196840)
    draws = rng.choice(delta,(10000,len(delta))).sum(axis=1)
    return dict(change=int(delta.sum()),omit_best=int(delta.sum()-delta.max()),
                higher=int((delta>0).sum()),lower=int((delta<0).sum()),by_game=delta.tolist(),
                interval=np.quantile(draws,[.025,.975]).tolist())


def audit(first,second):
    a,b = (tally(x) for x in (first,second))
    aa,bb = (tally(x,"strict") for x in (first,second))
    changes = [difference((a>=k).astype(int),(b>=k).astype(int)) for k in THRESHOLDS]
    gained = [int(((a>=k)&(b<k)).sum()) for k in THRESHOLDS]
    lost = [int(((a<k)&(b>=k)).sum()) for k in THRESHOLDS]
    return dict(powers=difference(a,b),strict=difference(aa,bb),
                runs=changes,gained=gained,lost=lost)


def timing(rows,base):
    """Find the first altered command on a common public prefix."""
    counts = {}
    details = []
    matched = []
    for a,b in zip(rows,base,strict=True):
        assert a["start"]==b["start"]
        if "early_issued" in a and "early_issued" in b and a["early_measured"][0]>0:
            if abs(a["early_measured"][0]/max(b["early_measured"][0],1.e-12)-1.)<=.1:
                matched.append([a["early_issued"],b["early_issued"],
                                a["early_measured"],b["early_measured"]])
        u,v = np.asarray(a["command"]),np.asarray(b["command"])
        first = np.flatnonzero(np.any(u!=v,axis=1))
        if not len(first):
            continue
        i = int(first[0])
        assert i>=a["start"]
        when = i/30.
        lead = [1000.*(hit[3]-when) for hit in b["hits"][:2]]
        d = (u[i]-v[i])[1:4]
        details.append(dict(relative=i-a["start"],before=lead,change=d.tolist()))
        counts[i-a["start"]] = counts.get(i-a["start"],0)+1
    lifts = [x["change"] for x in details]
    n = len(details)
    values = [x["before"][1] for x in details if len(x["before"])>1]
    return dict(changed=n,first_at=counts,
                preimpact=sum(bool(x["before"]) and x["before"][0]>0 for x in details),
                prereturn=sum(x>0 for x in values),
                return_lead=float(np.median(values)) if values else None,
                first_change_abs=None if not n else np.mean(np.abs(lifts),axis=0).tolist(),
                matched=len(matched),motion=None if not matched else np.mean(matched,axis=0).tolist())


def by_key(panel):
    labels = [w["group"] for w in panel["worlds"]]
    yield "all",np.arange(len(labels))
    if panel["name"] in ("steady","images"):
        desk = s.panel.GROUPS[:4]
        for name,pick in (("fitted",desk),("other",s.panel.GROUPS[4:]),
                          ("weak_fitted",("desk","damped")),("elastic_fitted",("elastic","delay"))):
            yield name,np.flatnonzero(np.isin(labels,pick))
        yield "shifted",np.flatnonzero([w["shifted"][0] for w in panel["worlds"]])


def compare(panel,target="carry"):
    data = panel["games"]
    report = {}
    for name,sub in by_key(panel):
        entries = {mode:[group[i] for i in sub] for mode,group in data.items()}
        flat = {mode:[x for row in games for x in row] for mode,games in entries.items()}
        against = {k:audit(entries[target],g) for k,g in entries.items() if k!=target}
        metrics = {k:describe(g) for k,g in flat.items()}
        static = [k for k in s.FIXED if k in metrics]
        fixed = max(static,key=lambda k:metrics[k]["powers"])
        changes = {k:timing(flat[target],flat[k]) for k in flat if k!=target}
        c = dict(keys=sub.tolist(),best_fixed=fixed,metrics=metrics,against=against,timing=changes)
        if "joint" in entries:
            c["active"] = {k:audit(entries["joint"],g) for k,g in entries.items() if k!="joint"}
        report[name] = c
    return report


def sections(rows):
    """All exposures remain in chronological order through unannounced changes."""
    ends = [0,4,8] if len(rows[0])==12 else [0]
    n = len(rows[0])//len(ends)
    levels = [sum(r[j]["power"] for r in rows) for j in range(len(rows[0]))]
    return dict(by_drop=levels,
                by_stage=[sum(levels[j:j+n]) for j in ends],
                after_entry=[sum(levels[j+1:j+n]) for j in ends],
                triples=[sum(x["power"]>=3 for r in rows for x in r[j:j+n]) for j in ends])


def earlier(panel):
    reference = read(s.panel.earlier.ROOT/"results.json.gz")
    old = reference["history"]
    record = {}
    for mode,key in (("context","last"),("reset","broad"),("quick","quick"),("desk","desk")):
        if mode not in panel["games"]:
            continue
        g = panel["games"][mode]
        for a,b in zip(g,old[key],strict=True):
            for r,q in zip(a,b,strict=True):
                for field in ("active","power","strict","issued","measured","coast"):
                    assert r[field]==q[field],(mode,field)
        record[mode] = int(tally(g).sum())
    return record


def agreement(steady,images):
    """Match all images to the corresponding proxy runs by complete setup."""
    by_id = {x["label"]:i for i,x in enumerate(steady["worlds"])}
    indices = [by_id[x["label"]] for x in images["worlds"]]
    assert [steady["worlds"][i] for i in indices]==images["worlds"]
    per = {}
    for key,mjpg in images["games"].items():
        proxy = [steady["games"][key][i] for i in indices]
        u,v = (tally(g,"active") for g in (proxy,mjpg))
        per[key] = dict(proxy=describe([x for row in proxy for x in row]),
                        jointly_active=int((u&v).sum()),
                        image_only=int((v&~u).sum()),proxy_only=int((u&~v).sum()),
                        active_both_power=[int(tally(g)[u&v].sum()) for g in (proxy,mjpg)])
    return per


def main():
    t0 = process_time()
    out = {}
    digests = {}
    for name in ("change","prior","steady","images"):
        path = s.ROOT/f"{name}.json.gz"
        digests[str(path)] = sha256(path.read_bytes()).hexdigest()
        panel = read(path)
        report = compare(panel)
        report["sequence"] = {k:sections(g) for k,g in panel["games"].items()}
        if name=="prior":
            report["repeated"] = earlier(panel)
        if name=="steady":
            steady = panel
        if name=="images":
            report["paired_sensor"] = agreement(steady,panel)
        report["cpu"] = panel["cpu"]
        out[name] = report
        print(name,report["all"]["best_fixed"],report["all"]["metrics"]["carry"]["powers"])
        del panel
    inputs = dict(digests,**s.pins())
    with (s.ROOT/"report.json").open("x") as f:
        json.dump(dict(scores=out,pins=inputs,cpu=process_time()-t0),f,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
