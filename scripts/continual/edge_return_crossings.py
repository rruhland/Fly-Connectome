"""CL1992. Identify regained disk crossings and distinguish power losses."""
from collections import Counter
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import speed_curve_loss as earlier, edge_return_report as report
from . import field_court as c

ROOT = report.ROOT
ORDER = ("x_mm","y_mm","radius_mm","plane_gap_mm","normal_mrad","center_y_mm",
         "ball_y_mm","ball_vy_mm_s","time_s","up_mm_s")


def location(sample):
    return [*earlier.geometry(sample).tolist(),float(np.arcsin(sample[c.NORMAL][1])*1.e3),
            float(sample[c.FACE][1]*1.e3),float(sample[c.BALL][1]*1.e3),
            float(sample[c.VELOCITY][1]*1.e3),float(sample[c.TIME]),float(sample[c.LIFT]*1.e3)]


def trace(samples,row):
    lane = samples.reshape(-1,26)
    mark = c.contacts(lane)
    np.testing.assert_array_equal(mark,np.asarray(row["hits"]).reshape(-1,7))
    hits = [location(lane[j]) for j in np.flatnonzero(lane[:,c.CLOSING]>0)]
    stop = np.flatnonzero(lane[:,c.LIVE]==0)
    miss = None
    cause = "horizon"
    if len(stop):
        j = int(stop[0])
        a,b = location(lane[j-1]),location(lane[j])
        if a[3]>=0 and b[3]<0 and b[2]>76.:
            miss = b
            cause = "disk"
        elif lane[j,14]<-.08:
            cause = "floor"
        else:
            cause = "other"
    return dict(hits=hits,miss=miss,cause=cause,active=row["active"],end=row["end"]/30.+1.e-8,
                power=row["power"],strict=row["strict"])


def issue(panel,mode):
    records = [r for g in panel["games"][mode] for r in g]
    attempts = []
    params = np.vstack([w["params"] for w in panel["worlds"]])
    for i in range(0,len(params),64):
        group = records[i:i+64]
        samples = c.Court(params[i:i+64]).advance(np.array([r["command"] for r in group]),dense=True)
        attempts.extend(trace(s,r) for s,r in zip(samples,group,strict=True))
    return attempts


def entry(row,index):
    """Plane location of a valid contact or of the first disk miss."""
    h = row["hits"]
    return h[index] if len(h)>index else row["miss"] if len(h)==index else None


def stage(row,index=3):
    if row["power"]>=index:
        return "powered"
    if row["power"]+1<index:
        return "earlier"
    point = entry(row,index)
    if point is None:
        return "no crossing"
    if point[8]>row["end"]:
        return "expired"
    if len(row["hits"])<=index:
        return "disk"
    return "slow" if point[9]<=50. else "short"


def locations(rows,contact):
    here = [entry(r,contact-1) for r in rows]
    values = [x for x in here if x is not None]
    inside = [int(len(r["hits"])>=contact and r["hits"][contact-1][8]<=r["end"]) for r in rows]
    out = dict(plane=len(values),contacts=sum(inside))
    if values:
        x = np.array(values)
        out.update(median=np.median(x,axis=0).tolist(),
                   magnitude=np.median(abs(x),axis=0).tolist(),
                   radius=np.quantile(x[:,2],[.1,.5,.9]).tolist())
    return out


def common(a,b):
    uh = []
    for j in range(4):
        pair = [(entry(x,j),entry(y,j)) for x,y in zip(a,b,strict=True)]
        all_points = [p for p in pair if None not in p]
        if not all_points:
            uh.append(dict(common=0))
            continue
        observation = np.asarray(all_points)
        d = observation[:,0]-observation[:,1]
        uh.append(dict(common=len(all_points),
                       magnitudes=np.median(abs(observation),axis=0).tolist(),
                       closer=int((d[:,2]<0.).sum()),further=int((d[:,2]>0.).sum()),
                       delta=np.median(d,axis=0).tolist()))
    return uh


def compare(a,b):
    pairs = list(zip(a,b,strict=True))
    groups = dict(missing=[i for i,(x,y) in enumerate(pairs) if stage(y)=="disk"],
                  retained=[i for i,(x,y) in enumerate(pairs) if y["power"]>=3],
                  gained=[i for i,(x,y) in enumerate(pairs) if x["power"]>=3 and y["power"]<3],
                  displaced=[i for i,(x,y) in enumerate(pairs) if x["power"]<3 and y["power"]>=3],
                  common_pair=[i for i,(x,y) in enumerate(pairs) if min(x["power"],y["power"])>=2])
    out = {}
    for key,index in groups.items():
        now = [a[i] for i in index]
        before = [b[i] for i in index]
        out[key] = dict(n=len(index),local=index,current=dict(Counter(stage(r) for r in now)),
                        old=dict(Counter(stage(r) for r in before)),
                        current50=sum(r["strict"]>=3 for r in now),
                        current45=sum(r["power"]>=3 for r in now),
                        previous=[locations(before,k) for k in (2,3,4)],
                        observed=[locations(now,k) for k in (2,3,4)],same=common(now,before))
    return out


def analyze(name):
    start = process_time()
    p = ROOT/f"{name}.json.gz"
    panel = report.compare.read(p)
    paths = [Path(__file__),Path(earlier.__file__),Path(report.__file__),p]
    groups = ("sense","curve","guard","static","tilt","side","side_flip","uncertain")
    samples = {k:issue(panel,k) for k in groups if k in panel["games"]}
    result = {}
    n = len(panel["worlds"][0]["params"])
    for key,sub in report.select(panel):
        if key not in ("all","fitted","weak","lively","ordinary"):
            continue
        ix = [int(i*n+j) for i in sub for j in range(n)]
        values = {k:[rows[j] for j in ix] for k,rows in samples.items()}
        comparisons = {k:compare(values["sense"],b) for k,b in values.items() if k!="sense"}
        summaries = {k:dict(states=dict(Counter(stage(r) for r in rows)),
                            fourth=locations(rows,4)) for k,rows in values.items()}
        result[key] = dict(index=ix,comparisons=comparisons,summary=summaries)
    if name=="earlier":
        prior = report.score.OLD.parent/"losses.json"
        paths.append(prior)
        source = json.loads(prior.read_text())["details"]["curve"]["events"]
        fitted = result["fitted"]
        missed = fitted["comparisons"]["curve"]["missing"]
        for old,local in zip(source,missed["local"],strict=True):
            j = fitted["index"][local]
            assert old["i"]*n+old["j"]==j and old["during"]
            np.testing.assert_array_equal(samples["curve"][j]["miss"][:4],old["at_loss"])
    data = dict(roles=samples,order=ORDER,results=result,cpu=process_time()-start,
                pins={str(path.resolve().relative_to(Path.cwd())):report.score.digest(path) for path in paths})
    report.score.live.records.save(f"{name}-crossings",data)
    a = result.get("fitted",result["all"])["comparisons"]["curve"]
    print(name,"miss",a["missing"]["current"],"lost",a["displaced"]["current"],
          "from",a["gained"]["old"],round(data["cpu"],2),flush=True)


if __name__=="__main__":
    import sys
    for label in sys.argv[1:]:
        analyze(label)
