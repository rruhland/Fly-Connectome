"""CL1992. Paired transfer, current and retained whole-arm costs."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import edge_return_score as score
from . import rebound_motion as motion, rebound_error_report as compare

ROOT = score.ROOT
PRIMARY = score.PRIMARY


def select(panel):
    label = np.asarray([w["group"] for w in panel["worlds"]])
    yield "all",np.arange(len(label))
    if panel["name"] in ("steady","earlier","images"):
        fitted = np.isin(label,score.setup.earlier.FITTED)
        yield "fitted",np.flatnonzero(fitted)
        yield "other",np.flatnonzero(~fitted)
        yield "shifted",np.flatnonzero([w["shifted"][0] for w in panel["worlds"]])
    if panel["name"]=="pressure":
        yield "ordinary",np.flatnonzero(~np.char.startswith(label,"weak"))
    for name in np.unique(label):
        yield str(name),np.flatnonzero(label==name)


def strict_counts(a,b):
    x,y = (compare.tally(row,"strict") for row in (a,b))
    threshold = np.asarray(compare.THRESHOLDS)
    x = x[:,:,None]>=threshold
    y = y[:,:,None]>=threshold
    return dict(gain=(x&~y).sum(axis=(0,1)).tolist(),loss=(y&~x).sum(axis=(0,1)).tolist())


def responsive(games,label,subset):
    chosen = {k:[v[i] for i in subset] for k,v in games.items()}
    flat = {k:[r for g in group for r in g] for k,group in chosen.items()}
    metrics = {}
    for k,rows in flat.items():
        m = score.previous.stats(rows)
        center = np.asarray([r["max_shift"] for r in rows])
        m.update(filtered=sum(r["filtered"] for r in rows),
                 nonzero=int((center>0).sum()),offset=np.quantile(center,[.5,.9,1.]).tolist())
        metrics[k] = m
    one = chosen[PRIMARY]
    against = {}
    for k,g in chosen.items():
        if k==PRIMARY:
            continue
        detail = compare.audit(one,g)
        detail["at50"] = strict_counts(one,g)
        detail["first"] = compare.sections(g)
        diffs = compare.tally(one)-compare.tally(g)
        detail["timeline"] = dict(early=diffs[:,0].sum().item(),
                                  after=diffs[:,1:].sum().item(),by_offer=diffs.sum(axis=0).tolist())
        if label in ("all","fitted"):
            detail["motion"] = compare.timing(flat[PRIMARY],flat[k])
        against[k] = detail
    return dict(indices=subset.tolist(),metrics=metrics,against=against,
                chronology={k:compare.sections(g) for k,g in chosen.items()})


def orientation(panel):
    rows = panel["games"][PRIMARY]
    errs = []
    for w,g in zip(panel["worlds"],rows,strict=True):
        for p,r in zip(w["params"],g,strict=True):
            v = r["orientation"]
            if v["present"]:
                errs.append(np.rad2deg(v["tilt"]-p[108]))
    if not errs:
        return dict(n=0)
    return dict(n=len(errs),mae=np.abs(errs).mean().item(),rms=np.mean(np.square(errs)).item()**.5,
                quantiles=np.quantile(errs,[0.,.1,.5,.9,1.]).tolist())


def move(panel):
    p = np.vstack([w["params"] for w in panel["worlds"]])
    keys = (PRIMARY,"curve","guard","static","tilt","freeze","broad")
    eligible = {k:[r for g in records for r in g] for k,records in panel["games"].items() if k in keys}
    issued = {k:motion.issue(rows,p) for k,rows in eligible.items()}
    n = len(panel["worlds"][0]["params"])
    record = {}
    for label,ix in select(panel):
        if label not in ("all","fitted","weak","lively","ordinary"):
            continue
        mask = np.repeat(np.isin(np.arange(len(panel["worlds"])),ix),n)
        summary = {k:motion.summary(a,mask) for k,a in issued.items()}
        for k,v in summary.items():
            v["limits"] = motion.limits(eligible[k],mask)
        one = issued[PRIMARY]
        results = {}
        for k,b in issued.items():
            if k==PRIMARY:
                continue
            results[k] = dict(joints=motion.speed_match(one,b,mask),
                              altered=motion.altered(one,b,eligible[k],mask),
                              heights=[motion.changed_peak(eligible[PRIMARY],eligible[k],mask,i)
                                       for i in (1,2,3,4)])
        record[label] = dict(metrics=summary,against=results)
    record["endpoints"] = {k:dict(early=motion.summary(a,(a["end"]>0)&(a["end"]<60)),
                                  horizon=motion.summary(a,a["end"]==60)) for k,a in issued.items()}
    return record


def image_check(panel,reference):
    index = [next(i for i,b in enumerate(reference["worlds"]) if b==w) for w in panel["worlds"]]
    result = {}
    for k,rows in panel["games"].items():
        proxy = [reference["games"][k][i] for i in index]
        a,b = (compare.tally(g,"active") for g in (proxy,rows))
        result[k] = dict(shared=int((a&b).sum()),proxy_only=int((a&~b).sum()),
                         image_only=int((b&~a).sum()),proxy=score.previous.stats(
                             [r for game in proxy for r in game]),
                         totals=[int(compare.tally(g)[a&b].sum()) for g in (proxy,rows)])
    return result


def report(name):
    start = process_time()
    source = ROOT/f"{name}.json.gz"
    data = compare.read(source)
    assert data["pins"]==score.inputs()
    assert data["name"]==name and tuple(data["games"])==score.STUDIES[name]
    selection = {k:responsive(data["games"],k,ix) for k,ix in select(data)}
    if "freeze" in data["games"]:
        for g,h in zip(data["games"][PRIMARY],data["games"]["freeze"],strict=True):
            assert g[0]["command"]==h[0]["command"]
    paths = [source,Path(__file__),Path(compare.__file__),Path(motion.__file__)]
    out = dict(name=name,scores=selection,motion=move(data),orientation=orientation(data),cpu=data["cpu"])
    if name=="images":
        paths.append(ROOT/"steady.json.gz")
        out["paired"] = image_check(data,compare.read(paths[-1]))
    out["pins"] = {str(p.resolve().relative_to(Path.cwd())):score.digest(p) for p in paths}
    out["report_cpu"] = process_time()-start
    score.live.records.save(f"{name}-report",out)
    print(name,out["orientation"],round(out["report_cpu"],2),flush=True)


if __name__=="__main__":
    import sys
    for label in sys.argv[1:]:
        report(label)
