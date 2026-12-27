"""CL1883. Offline clocks for historical observations and simulated matched states."""
from pathlib import Path
import numpy as np

from . import drift_evidence_score as data, depth_rescue_score as live, depth_practice as skill
from .depth_rescue_score import study, bench, films, sessions, pair

ROOT = Path("artifacts/cl1883_desk_deadline")
RESULT = ROOT/"results.json.gz"
AGES = (10,40,70)
EVENTS = ("issued","pitch","depth")


def labels(series,kept):
    frames = series.frames
    s = list(data.obs.observations(frames,kept))
    lows = [(q.stamp,p.read) for a,q,p in zip(s,s[1:],s[2:]) if q.gap < min(3.8,a.gap,p.gap)][:3]
    assert lows[:2]==data.obs.labels(frames,kept)
    if len(lows)<2:
        return dict(lows=lows)
    (a,t),(b,_) = lows[:2]
    return dict(lows=lows,period=b-a,lead=b-t,second=b,long=b-a>=8*1000/30)


def observed(key,series):
    return dict(seed=key,raw=labels(series,False),kept=labels(series,True))


def onset(r):
    a = next((d["gate"]["read"] for d in r["detections"] if d["gate"]["verified"]),None)
    assert a==next((t["obs"]["now"] for t in r["trace"] if t["started"]),None)
    return a


def timing(r,entry):
    row = observed(r["seed"],data.simulation(r["detections"]))
    a = onset(r)
    actual = [] if a is None else [1000*(c["time"]-a) for c in r["contacts"][:3]]
    return dict(row,entered=entry,actual=actual,activated=a is not None)


def changes(r,v):
    start = onset(r)
    assert start==onset(v)
    out = dict.fromkeys(EVENTS)
    for t,b in zip(r["trace"][16:],v["trace"][16:],strict=True):
        assert t["obs"]["now"]==b["obs"]["now"]
        delta = (np.array(t["measured"])-b["measured"])[1:4]
        flags = t["issued"]!=b["issued"],np.max(np.abs(delta))>=.5*skill.STEP,abs(skill.target(delta)[0])>=1.
        for k,flag in zip(EVENTS,flags,strict=True):
            if out[k] is None and flag:
                assert start is not None and t["obs"]["now"]>=start
                out[k] = 1000*(t["obs"]["now"]-start)
    return out


def quad(x):
    return [len(x),*np.percentile(x,[25,50,75])] if x else [0,None,None,None]


def summary(rows,k,age=0):
    pairs = [r for r in rows if "period" in r[k]]
    d = dict(n=len(rows),pairs=len(pairs),third=sum(len(r[k]["lows"])>=3 for r in pairs),
             period=quad([r[k]["period"] for r in pairs]),long=sum(r[k]["long"] for r in pairs),
             second=quad([r[k]["second"]-age for r in pairs]),lead=quad([r[k]["lead"]-age for r in pairs]))
    if "actual" in rows[0]:
        has = [r for r in rows if len(r["actual"])>=2]
        good = [r for r in pairs if len(r["actual"])>=2 and
                max(abs(r["actual"][j]-r[k]["lows"][j][0]) for j in range(2))<=50]
        d.update(actual=len(has),missing=sum("period" not in r[k] for r in has),wrong=len(pairs)-len(good),
                 activated=sum(r["activated"] for r in rows),entered=sum(r["entered"] for r in rows),
                 agreement=[[sum(r[k]["long"]==p and r["entered"]==q for r in pairs)
                             for q in (False,True)] for p in (False,True)],
                 lead_actual=quad([r["actual"][1]-r[k]["lows"][0][1] for r in good]))
    return d


def counts(rows,role,due):
    return [sum(r[role][k] is not None and r[role][k]<due(r) for r in rows) for k in EVENTS]


def compare(rows,role,desk):
    part = [[r for r in rows if len(r["actual"])>j] for j in (1,2)]
    return dict(times={k:quad([r[role][k] for r in rows if r[role][k] is not None]) for k in EVENTS},
                contact=[[len(group),*counts(group,role,lambda r:r["actual"][j])]
                         for j,group in zip((1,2),part,strict=True)],
                budget={str(v["seed"]):{str(age):counts(rows,role,lambda r:v["kept"]["second"]-age)
                                        for age in AGES} for v in desk if "period" in v["kept"]})


def main():
    pins = {}
    desk = [observed(key,s) for key,s in data.desk(pins)]
    files = [ROOT/"PROTOCOL.md",Path(__file__),bench.BANK,live.RESULT,
             *(Path(m.__file__) for m in (data,data.lens,data.obs,data.model,skill,study,live,bench))]
    def pull(path):
        files.append(path)
        r, = pair.read(path)
        return r
    earlier,fresh = [],[]
    for d in pair.read(bench.BANK)["records"]:
        r = pull(Path(d["file"]))
        assert r["seed"]==d["seed"]
        earlier.append(timing(r,d["entry"] is not None))
    for ref in pair.read(live.RESULT)["rows"]:
        i = ref["i"]
        r = pull(study.path(i,"online"))
        row = timing(r,ref["online"]["switch"] is not None)
        for k in ("base","fixed"):
            v = pull(study.path(i,k)) if study.use(i,k) else r
            row[k] = changes(r,v)
            assert (row[k]["issued"] is None)==(ref["first"][k] is None)
        fresh.append(row)
    assert (len(desk),len(earlier),len(fresh))==(8,120,24)
    groups = dict(desk=desk,earlier=earlier,fresh=fresh)
    stats = {name:{k:summary(rows,k,40 if name=="desk" else 0) for k in ("kept","raw")}
             for name,rows in groups.items()}
    stresses = {k:compare(fresh,k,desk) for k in ("base","fixed")}
    pins.update(films.src.pins(files))
    sessions.base.write(RESULT,dict(groups=groups,stats=stats,stresses=stresses,pins=pins,cpu=pair.cpu()))
    print(stats,stresses,pair.cpu())


if __name__=="__main__":
    main()
