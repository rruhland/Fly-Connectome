"""CL1770. Matched reissue, timing diagnostics and displacement accounting."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import bounce_alternative as trial

OUT = trial.ROOT/"results.json.gz"
ROLES = ("original","contraction","score","original_fixed","contraction_fixed","score_fixed")


def taps(h):
    arrived,enter,returned = trial.spans(h)
    c = h[:,:,1]
    dt = c[2,:,3]-c[0,:,3]
    valid = arrived & (dt>0.)
    slope = np.divide(c[2,:,0]-c[0,:,0],dt,out=np.zeros_like(dt),where=valid)
    t = h[:,:,2,3]
    return dict(arrived=arrived,enter=enter,returned=returned,slope=slope,
                valid=valid,third=(t>0.).all(axis=0),observed=1000.*np.ptp(t,axis=0))


def row(previous,engines,example,gains):
    play,original,triplet = engines
    e,x,h,state,old = example
    p, = e["p"]
    k,end = e["r"]["start"],e["stop"]
    base = previous.base
    initial = np.repeat(state[None],len(gains),axis=0)
    inputs = trial.rates(x,h,gains)
    batch = [play(p,e,inputs,initial.copy(),learning=mode) for mode in ("carry","fixed")]
    cmd,pos = map(np.concatenate,zip(*batch,strict=True))
    previous.validate(e,cmd)
    hits = triplet(p,cmd,e["setup"])
    np.testing.assert_array_equal(hits[1,:,:,:6],original(p,cmd,e["setup"])[:,:,:6])
    for r,j in [(0,0),(2,1)]:
        np.testing.assert_array_equal(hits[r,:,0,[0,2,3,4,5]],hits[1,:,0,[0,2,3,4,5]])
        present = hits[1,:,0,3]>0
        np.testing.assert_allclose(hits[r,present,0,6]-hits[1,present,0,6],
                                   (-1,1)[j]*trial.DELTA,rtol=0,atol=1.e-12)
    n,high = trial.grades(base,hits,e["deadline"])
    phases,high_phases = previous.grade(original,e,cmd)
    np.testing.assert_array_equal(n[1],phases[6])
    np.testing.assert_array_equal(high[1],high_phases[6])
    for r,j in (("active",0),("fixed",3)):
        np.testing.assert_array_equal(cmd[j,:,1:4],old[r]["pitch"][0])
        for key,value in (("phases",phases),("high_phases",high_phases)):
            np.testing.assert_array_equal(value[:,j],np.array(old[r][key])[:,0])
    motion = []
    if k is not None:
        turns,issued,travel = base.motion.motion(e,pos,cmd)[1:]
        for u,q in zip(cmd,pos,strict=True):
            measured = base.run.audit.archive.measured(p,u)
            np.testing.assert_allclose(q,measured[:-1,1:4],rtol=0,atol=1.e-8)
            motion.append(base.run.audit.motion(p,u,k,end))
    else:
        turns,issued,travel = [np.zeros(len(cmd),int)]*3
    first = [next((t-k for t,a in enumerate(u) if not np.array_equal(a,cmd[j//3*3,t])),None)
             for j,u in enumerate(cmd)]
    return dict(panel=old["panel"],seed=old["seed"],offer=e["r"]["offer"],surface=p[109],
                start=k,stop=end,deadline=e["deadline"],first=first,group=e["r"]["group"],
                pitch=cmd[:,:,1:4].astype(int),turns=turns,issued=issued,travel=travel,motion=motion,
                n=n,high=high,phases=phases,high_phases=high_phases,contacts=hits[:,:,:4],
                penalty=trial.cost(hits,n),**taps(hits))


def contrast(a,b):
    """A minus B, with paired displacements and omission sensitivity."""
    d = a-b
    return dict(delta=d.sum(0),gains=d.clip(min=0).sum(0),losses=(-d).clip(min=0).sum(0),
                lost=((a==0)&(b>0)).sum(0),won=((a>0)&(b==0)).sum(0),
                omit=d.sum(0)-d.max(0))


def totals(n):
    return dict(total=n.sum(0),reached={i:(n>=i).sum(0) for i in (1,2,3,4,8)},
                median=np.median(n,axis=0),vs_original=contrast(n,n[:,[0,0,0,3,3,3]]),
                vs_fixed=contrast(n[:,:3],n[:,3:]))


def summary(rows):
    def load(k):
        return np.stack([r[k] for r in rows])
    n,high = load("n"),load("high")
    reliable = n.min(1)>0
    shared = reliable[:,:3].all(axis=1)
    all_third = shared & load("third")[:,:3].all(axis=1)
    all_slope = shared & load("valid")[:,:3].all(axis=1)
    def common(key,mask):
        return load(key)[mask,:3].mean(0) if mask.any() else None
    result = dict(attempts=len(rows),active=sum(r["start"] is not None for r in rows),
                  changed=(load("first")!=None).sum(0),  # noqa: E711
                  opened=reliable.sum(0),arrived=load("arrived").sum(0),
                  shared=shared.sum(),shared_third=all_third.sum(),shared_slope=all_slope.sum(),
                  enter=common("enter",shared),returned=common("returned",shared),
                  contracted=(load("enter")[shared,:3]>load("returned")[shared,:3]).sum(0),
                  actual=common("observed",all_third),predicted=common("returned",all_third),
                  slope=common("slope",all_slope),negative=(load("slope")[all_slope,:3]<0).sum(0),
                  turns=load("turns").sum(0),issued=load("issued").sum(0),
                  travel=load("travel").max(0),disturbed_totals=n.sum(0),
                  disturbed_openings=(n>0).sum(0),penalty=load("penalty").mean(0))
    for key,a in (("n",n),("high",high)):
        result[key] = totals(a[:,1])
        result[key+"_floor"] = totals(a.min(axis=1))
        result[key+"_clock"] = totals(load("phases" if key=="n" else "high_phases").min(1))
    active = [r for r in rows if r["motion"]]
    if active:
        size = np.array([r["stop"]-r["start"] for r in active])
        spans = [r["motion"] for r in active]
        result["hold"] = np.max([[a["hold_deg"] for a in b] for b in spans],axis=0)
        result["all_axes"] = {}
        for kind in ("issued","measured"):
            def values(key):
                return np.asarray([[a[kind][key] for a in b] for b in spans])
            result["all_axes"][kind] = dict(rapid=values("rapid").sum(0),
                turns=values("axis_turns").sum(0),speed=np.average(values("speed"),axis=0,weights=size),
                jerk=np.average(values("jerk_per_speed"),axis=0,weights=size))
    return result


def main():
    from . import strike_revision as previous
    fit = json.loads(trial.FIT.read_bytes())
    base = previous.base
    assert base.src.pins(map(Path,fit["pins"])) == fit["pins"]
    gains = np.stack([np.zeros(trial.DIM),*(fit["fits"][name]["gains"] for name in ROLES[1:3])])
    files = [*trial.inputs(previous),trial.FIT,Path(__file__)]
    with trial.runtime(base) as engines:
        rows = [row(previous,engines,ex,gains) for ex in trial.cases(previous,files,False)]
    assert len(rows) == 88
    stats = {str(panel):summary([r for r in rows if r["panel"]==panel])
             for panel in sorted(set(r["panel"] for r in rows))}
    stats.update(all=summary(rows),first=summary([r for r in rows if r["offer"]==0]))
    output = dict(roles=ROLES,rows=rows,stats=stats,cpu=trial.cpu(),pins=base.src.pins(files))
    payload = json.dumps(output,default=lambda v:v.tolist(),allow_nan=False).encode()
    with OUT.open("xb") as f:
        f.write(gzip.compress(payload,mtime=0))
    print(output["cpu"],stats["all"]["returned"],stats["all"]["n"]["total"])


if __name__ == "__main__":
    main()
