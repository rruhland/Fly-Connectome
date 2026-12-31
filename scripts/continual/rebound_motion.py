"""CL1968. Diagnostic reissue for axis-specific movement and blade settling."""
import json
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import rebound_error_report as report, field_rates_score as audit, field_court as c

ROOT = report.s.ROOT
MODES = ("carry","reset","quick","desk","fixed","body","wrong")


def held(path):
    """Per-axis travel and excursion outside the interval formed by both ends."""
    hi = np.maximum(path[:,0],path[:,-1])
    lo = np.minimum(path[:,0],path[:,-1])
    above = np.maximum(0.,path.max(axis=1)-hi)
    below = np.maximum(0.,lo-path.min(axis=1))
    delta = np.diff(path,axis=1)
    return dict(path=np.abs(delta).sum(axis=1),excess=np.maximum(above,below),
                length=np.linalg.norm(delta,axis=2).sum(axis=1),
                shift=np.linalg.norm(path[:,-1]-path[:,0],axis=1),
                peak=np.linalg.norm(delta,axis=2).max(axis=1)*30.)


def issue(rows,params):
    """No re-optimization. Feed the exact archived targets to independent lanes."""
    world = c.Court(params)
    u = np.array([r["command"] for r in rows],dtype=float)
    n,steps,_ = u.shape
    end = np.array([r["end"] for r in rows])
    start = np.array([r["start"] for r in rows])
    ok = end-start>=15
    frames = world.advance(np.concatenate((u,np.repeat(u[:,-1:],15,axis=1)),axis=1))
    q = np.concatenate((world.start[:,None,c.Q],frames[:,:,c.Q]),axis=1)
    center = np.concatenate((world.start[:,None,c.FACE],frames[:,:,c.FACE]),axis=1)
    u = np.concatenate((np.zeros((n,1,5)),u),axis=1)
    np.testing.assert_allclose(audit.motion(q[:,:steps+1]),[r["measured"] for r in rows],atol=1.e-10)
    np.testing.assert_allclose(audit.motion(u),[r["issued"] for r in rows],atol=1.e-10)
    tail = end[:,None]+np.arange(16)
    lane = np.arange(n)[:,None]
    joint = held(q[lane,tail])
    face = held(center[lane,tail]*1.e3)
    np.testing.assert_allclose(joint["length"],[r["coast"] for r in rows],atol=1.e-11)
    # Inactive rows do not enter any of the early-window statistics.
    at = np.where(ok,start,0)[:,None]+np.arange(16)
    parts = []
    for x in (u,q):
        early = x[lane,at]
        parts.append(np.stack([audit.motion(early[:,:,k:k+1]) for k in range(5)],axis=1))
    return dict(u=u[:,1:],q=np.rint(q[:,1:steps+1]),ok=ok,end=end,joint=joint,face=face,
                issued=parts[0],measured=parts[1],start=start)


def mean(x):
    return None if not len(x) else np.mean(x,axis=0).tolist()


def summary(current,subset):
    armed = subset & (current["end"]>0)
    early = subset & current["ok"]
    out = dict(active=int(armed.sum()),early=int(early.sum()),
               **{k:mean(current[k][early]) for k in ("issued","measured")})
    for name in ("face","joint"):
        out[name] = {k:dict(mean=mean(x[armed]),maximum=x[armed].max(axis=0).tolist(),
                             p95=np.quantile(x[armed],.95,axis=0).tolist())
                     for k,x in current[name].items()} if armed.any() else None
    return out


def speed_match(a,b,subset):
    matches = []
    for j in range(5):
        x,y = a["measured"][:,j,0],b["measured"][:,j,0]
        mask = subset & a["ok"] & b["ok"] & (y>1.e-6) & (abs(x-y)<=.10*y)
        matches.append(dict(n=int(mask.sum()),issued=[mean(v["issued"][mask,j]) for v in (a,b)],
                            measured=[mean(v["measured"][mask,j]) for v in (a,b)]))
    return matches


def altered(a,b,baseline,subset):
    change = np.any(a["u"]!=b["u"],axis=2)
    steps = change.shape[1]
    hit = np.array([x["hits"][1][3] if len(x["hits"])>1 else np.inf for x in baseline])
    possible = np.isfinite(hit) & subset & change.any(axis=1)
    first = np.where(change.any(axis=1),change.argmax(axis=1),steps)
    q = np.any(a["q"]!=b["q"],axis=2)
    actual = np.where(q.any(axis=1),q.argmax(axis=1)+1,steps+1)
    assert np.all((actual==steps+1)|(actual>first))
    have = possible & (actual<=steps)
    return dict(changed=int((change.any(axis=1)&subset).sum()),hit2=int(possible.sum()),
                encoder=int(have.sum()),pre_hit2_target=int((possible&(first<hit*30.)).sum()),
                pre_hit2_encoder=int((have&(actual<hit*30.)).sum()),
                lag_reads=None if not have.any() else np.quantile(actual[have]-first[have],[.1,.5,.9]).tolist(),
                lead_ms=None if not have.any() else np.quantile(1.e3*(hit[have]-actual[have]/30.),[.1,.5,.9]).tolist())


def limits(rows,subset):
    """Classify the next unmet return. Full-horizon rises are upper bounds."""
    result = []
    for index in range(1,5):
        labels = {}
        for r,keep in zip(rows,subset,strict=True):
            if not keep or r["power"]<index-1:
                continue
            if r["power"]>=index:
                key = "powered"
            elif not r["active"]:
                key = "wait"
            elif len(r["hits"])<=index:
                key = "no_contact"
            else:
                h = r["hits"][index]
                if h[3]>r["end"]/30.+1.e-8:
                    key = "after_expiry"
                elif h[0]<=.05:
                    key = "slow"
                elif h[1]<.045:
                    key = "short"
                else:
                    key = "peak_truncated"
            labels[key] = labels.get(key,0)+1
        result.append(labels)
    return result


def changed_peak(new,old,subset,index=3):
    """Describe local and absolute height when both reach the prior stage."""
    pairs = []
    total = 0
    for a,b,keep in zip(new,old,subset,strict=True):
        if not keep or a["power"]<index or b["power"]>=index:
            continue
        total += 1
        if b["power"]!=index-1 or len(b["hits"])<=index:
            continue
        h,j = a["hits"][index],b["hits"][index]
        if j[3]>b["end"]/30.+1.e-8:
            continue
        d = np.subtract(h,j)*1.e3
        pairs.append([d[0],d[1],d[3],d[4],d[4]+d[1]])
    return dict(total=total,matched=len(pairs),
                median=None if not pairs else np.median(pairs,axis=0).tolist(),
                higher=sum(int(x[4]>0) for x in pairs))


def diagnostic(panel):
    params = np.vstack([x["params"] for x in panel["worlds"]])
    n = len(panel["worlds"][0]["params"])
    rows = {k:[r for group in panel["games"][k] for r in group] for k in MODES if k in panel["games"]}
    reissue = {k:issue(seq,params) for k,seq in rows.items()}
    result = {}
    for label,indices in report.by_key(panel):
        subset = np.repeat(np.isin(np.arange(len(panel["worlds"])),indices),n)
        metrics = {k:summary(x,subset) for k,x in reissue.items()}
        for k,metric in metrics.items():
            metric["limits"] = limits(rows[k],subset)
        comparisons = {}
        for key,x in reissue.items():
            if key!="carry":
                a = reissue["carry"]
                comparisons[key] = dict(match=speed_match(a,x,subset),
                                        timing=altered(a,x,rows[key],subset),
                                        changes=[changed_peak(rows["carry"],rows[key],subset,k)
                                                 for k in (1,2,3)])
        result[label] = dict(metrics=metrics,comparisons=comparisons)
    result["endpoints"] = {
        key:dict(expired=summary(a,(a["end"]>0)&(a["end"]<60)),
                 horizon=summary(a,a["end"]==60))
        for key,a in reissue.items()}
    return result


def main():
    t0 = process_time()
    out = {}
    inputs = [Path(__file__),ROOT/"MOTION.md",ROOT/"inputs.sha256"]
    for label in ("steady","change","prior","images"):
        path = ROOT/f"{label}.json.gz"
        inputs.append(path)
        out[label] = diagnostic(report.read(path))
        arms = out[label]["all"]["metrics"]["carry"]
        print(label,arms["active"],arms["face"]["length"],flush=True)
    hashes = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in inputs}
    with (ROOT/"motion.json").open("x") as stream:
        json.dump(dict(scores=out,pins=hashes,cpu=process_time()-t0),stream,allow_nan=False,indent=1)


if __name__=="__main__":
    main()
