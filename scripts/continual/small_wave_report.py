"""CL2011. Reissue responsive references only for independent scoring."""
from hashlib import sha256
from time import process_time

import numpy as np

from . import small_retain_report as earlier
from . import small_wave_panel as panel
from .small_wave_diagnose import ROOT, SIGNS, audit, c, last, load, save, triggers


def median(x):
    return np.median(x,axis=0) if len(x) else None


def contacts(params, rows, tapes):
    """Valid before expiry. Include local lift, rise, radius, time, approach
    and apparent rebound. Append signed 33 ms movements of the three pitches.
    """
    n = len(rows)
    obs = np.full((n,4,10), np.nan)
    idx = np.arange(tapes["u"].shape[1])[None,:]
    active = (idx>=tapes["start"][:,None]) & (idx<tapes["end"][:,None])
    trigger = triggers(tapes["u"],active)
    for start in range(0,n,36):
        loc = slice(start,start+36)
        world = c.Court(params[loc])
        u = tapes["u"][loc]
        dense = world.advance(u, dense=True)
        tail = world.advance(np.repeat(u[:,-1:],15,axis=1))
        checked = audit.measured(dense,u,active[loc],tail)
        for j,(row,v,lane) in enumerate(zip(rows[loc],checked,dense,strict=True)):
            for key in ("power", "strict", "hits", "first", "active"):
                if v[key]!=row[key]:
                    raise ValueError((start+j,key))
            span = lane[:row["end"]].reshape(-1,26)
            hits = c.contacts(span)[:4]
            ids = np.flatnonzero(span[:,c.CLOSING]>0)[:4]
            q = np.vstack((world.start[j,2:5],span[:,2:5]))
            dq = q[ids+1]-q[np.maximum(ids-21,0)]
            obs[start+j,:len(hits)] = np.column_stack((hits,dq))
    return dict(data=obs, trigger=np.array([x[0] if x else np.inf for x in trigger]))


def impacts(hits, mask):
    trigger = hits["trigger"][mask]
    summary = []
    for block in hits["data"][mask].transpose(1,0,2):
        valid = np.isfinite(block[:,0])
        active = trigger<block[:,3]
        summary.append(dict(n=valid.sum(), median=median(block[valid]), earlier_wave=active.sum(),
                            upward=(block[:,0]>.05).sum(),
                            powered=((block[:,0]>.05)&(block[:,1]>=.045)).sum()))
    return dict(eligible_wave=np.isfinite(trigger).sum(), median_s=median(trigger[np.isfinite(trigger)]),
                impacts=summary)


def paired_hits(a, b, mask):
    out = []
    for i in range(4):
        x,y = (v["data"][mask,i] for v in (a,b))
        same = np.isfinite(x[:,0]) & np.isfinite(y[:,0])
        out.append(dict(n=same.sum(), newer=median(x[same]), prior=median(y[same]),
                        delta=median((x-y)[same])))
    return out


def worst(counts):
    """Pair copies by the same underlying offer. Each sign has its own memory."""
    result = {}
    for k,v in counts.items():
        result[k] = {metric: x[:,1:].reshape(len(x)//3,3,-1).min(axis=1)
                     for metric,x in v.items() if metric in ("power","strict")}
    scores = {k:{m:dict(total=x.sum(), runs=(x[:,:,None]>=earlier.LEVELS).sum(axis=(0,1)),
                         by_offer=x.sum(axis=0)) for m,x in v.items()} for k,v in result.items()}
    ids = np.arange(len(result["prior"]["power"]))
    diffs = {k:earlier.paired(result["initial"],v,ids,True)
             for k,v in result.items() if k!="initial"}
    return dict(scores=scores, differences=diffs)


def parts(name, spec):
    labels = np.array(spec["groups"])
    weak = np.isin(labels,("weak","slow_weak"))
    yield "all", np.ones(len(labels),dtype=bool)
    if name=="weak":
        for i,sign in enumerate(SIGNS):
            yield str(sign), np.arange(len(labels))%3==i
    if name=="ordinary":
        fitted = np.isin(labels,last.earlier.FITTED)
        yield "nonweak_fitted", fitted & ~weak
        yield "nonfitted", ~fitted
    if name!="weak":
        yield "weak", weak
    for k in np.unique(labels):
        yield str(k), labels==k
    yield "shifted", np.asarray(spec["shifted"])


def report(name, spec, games):
    n,t,p = np.shape(spec["params"])
    params = np.asarray(spec["params"]).reshape(-1,p)
    ids = np.arange(n)//(3 if name=="weak" else 1)
    rows = {k:[r for g in v for r in g] for k,v in games.items()}
    counts = {k:{m:np.asarray([r[m] for r in v]).reshape(n,t) for m in ("power","strict","active")}
              for k,v in rows.items()}
    for sessions in games.values():
        for a,b in zip(sessions,games["prior"],strict=True):
            assert all(a[0][k]==v for k,v in b[0].items() if k!="after")
    tapes = {k:earlier.single.replay(c.Court(params),v) for k,v in rows.items()}
    hits = {k:contacts(params,v,tapes[k]) for k,v in rows.items()}
    groups = {}
    for key, subset in parts(name,spec):
        if not subset.any():
            continue
        result = {}
        for period, pick in earlier.intervals(name,t):
            detail = period=="after" and key in ("all","-1","0","1","nonweak_fitted")
            scope = np.ix_(subset,pick)
            mask = (subset[:,None]&pick[None,:]).ravel()
            scores,diffs = {},{}
            for k,v in rows.items():
                selected = [r for r,ok in zip(v,mask,strict=True) if ok]
                scores[k] = earlier.summarize(selected,mask,tapes[k],detail=detail)
                if detail:
                    scores[k].update(impacts(hits[k],mask), limits=earlier.motion.limits(v,mask))
            for a,b in [("initial",k) for k in games if k!="initial"]+[("prior","frozen")]:
                x,y = ({m:v[scope] for m,v in counts[k].items()} for k in (a,b))
                r = earlier.paired(x,y,ids[subset],detail)
                if detail:
                    r.update(match=earlier.motion.speed_match(tapes[a],tapes[b],mask),
                             hits=paired_hits(hits[a],hits[b],mask),
                             timing=earlier.motion.altered(tapes[a],tapes[b],rows[b],mask))
                diffs[f"{a}-{b}"] = r
            result[period] = dict(scores=scores, differences=diffs)
        result["by_offer"] = {k:{m:v[subset].sum(axis=0) for m,v in x.items()}
                              for k,x in counts.items()}
        groups[key] = result
    return dict(groups=groups, worst=worst(counts) if name=="weak" else None)


def main():
    t0 = process_time()
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Input changed")
    cpu = {k:load(ROOT/f"{k}.json.gz")["cpu"] for k in ("pilot","diagnosis")}
    with np.load(panel.trial.FIT) as data:
        cpu["practice"] = float(data["cpu"])
    results = {}
    rosters = load(ROOT/"roster.json.gz")
    for name in panel.MODES:
        data = load(ROOT/f"{name}.json.gz")
        if data["lock"]!=sha256(panel.LOCK.read_bytes()).hexdigest():
            raise ValueError(name)
        cpu[name] = data["cpu"]
        results[name] = report(name,rosters[name],data["games"])
        print(name,{k:s["powers"] for k,s in results[name]["groups"]["all"]["after"]["scores"].items()},
              round(process_time()-t0,2),flush=True)
    cpu["report"] = process_time()-t0
    print(cpu, sum(cpu.values()), flush=True)
    save(ROOT/"report.json.gz",dict(panels=results,cpu=cpu))


if __name__=="__main__":
    main()
