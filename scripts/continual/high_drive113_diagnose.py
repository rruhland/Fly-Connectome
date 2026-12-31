"""CL2113. Distinguish a cue's uncertainty from measured movement error after the lock."""
from pathlib import Path
import sys
import numpy as np

from . import high_drive113_family as experiment, high_drive113_stats as stats
from .high_drive113_cases import ROOT,TRAIN,VALID,checked,save,fit,sample

OUT = ROOT/"diagnosis.json"


def radius(g):
    a = g["approach"]
    gap = np.subtract(a[1:4],a[4:7])
    n = np.array(a[7:10])
    tangent = (gap-(gap@n)*n)*1000.
    return [*tangent,float(np.linalg.norm(tangent))]


def predictions(row,plane):
    """Separate archived optical estimates, using no packets beyond the named tick."""
    now = row["f"]
    series = row["packet"]
    forecast = {"cue":(0,now)}
    rise = next((k for k,q in enumerate(series) if q and q[5]>0.),None)
    if rise is not None:
        for delta in (4,8):
            t = rise+delta
            if t<len(series):
                forecast[f"rise{delta}"] = t,sample.high.arc.prior.second(t,series[t])
    for t,q in enumerate(series):
        if q and q[1]<=-1.16 and q[4]<-.85 and q[5]>0.:
            forecast["gate"] = t,sample.high.arc.prior.second(t,q)
            break
    return {k:dict(tick=t,error_mm=1000.*(plane[3]-f[1]),lead=now[2]*60.-7.-t,
                   held=row["base"]["approach"][0]*60.-t)
            for k,(t,f) in forecast.items() if f is not None}


def summarize(rows):
    def optical(name):
        available = [r["read"][name] for r in rows if name in r["read"]]
        if not available:
            return None
        err = np.array([m["error_mm"] for m in available])
        return dict(n=len(available),mae=float(abs(err).mean()),signed=stats.quantiles(err),
                    lead=stats.quantiles([m["lead"] for m in available]),
                    held=stats.quantiles([m["held"] for m in available]))
    return dict(n=len(rows),upper=sum(r["upper"] for r in rows),
                separate_panels=len({r["index"][0] for r in rows}),
                separate_games=len({tuple(r["index"][:2]) for r in rows}),
                right=sum(r["x"]>0. for r in rows),
                nearest_legal=sum(r["neighbor_legal"] for r in rows),
                active=sum(r["active"] for r in rows),
                retained=sum(r["held"] for r in rows),
                delivered=sum(r["drive"] for r in rows),
                speed=stats.quantiles([r["rebound"] for r in rows]),
                reads={key:optical(key) for key in ("cue","rise4","rise8","gate")})


def families(data):
    def detail(rows):
        grade = np.array([[r["legal"] for r in group["family"]] for group in rows])
        onset = np.array([[r["rebound"][6] for r in group["family"]] for group in rows])
        height = np.array([[r["plane"][3] for r in group["family"]] for group in rows])
        return dict(n=len(rows),total=grade.sum((0,1)).tolist(),all_won=grade.all(1).sum(0).tolist(),
                legal_once=grade.any(1).sum(0).tolist(),
                family_win_rate=stats.quantiles(grade.mean(1)),
                mixed=np.logical_and(grade.any(1),~grade.all(1)).sum(0).tolist(),
                spread_mm=stats.quantiles(1000.*np.ptp(height,axis=1)),
                near_spread_mm=stats.quantiles(1000.*np.ptp(height[:,6:11],axis=1)),
                rebound_range=stats.quantiles(np.ptp(onset,axis=1)))
    return dict(all=detail(data),upper=detail([r for r in data if r["fault"]]))


def run():
    files = {Path(__file__),Path(experiment.__file__),Path(stats.__file__)}
    source = [r for path in (TRAIN,VALID) for r in checked(path,files)["rows"]]
    results = [r for path in experiment.graded.OUT.values() for r in checked(path,files)["rows"]]
    profile = checked(experiment.OUT,files)["rows"]
    models = sample.high.load(files)
    public = np.array([r["f"] for r in source])
    public[:,[0,3]] *= np.sign(public[:,0:1])
    width = np.std(public,axis=0)
    output = []
    for i,(r,test) in enumerate(zip(source,results,strict=True)):
        assert test["flight"]==r["flight"]
        primary = test["results"]["held"]["grades"][0]
        chosen = test["results"].get("drive",test["results"]["held"])["grades"][0]
        _,reader = fit.replay(r,models,np.zeros((2,5)))
        upper = bool(not primary["win"] and reader.signal is not None and reader.signal.kind==0)
        valid = r["index"][0] in ("reserve","field_hold","recent_hold","stride_hold")
        assert valid or upper==r["fault"]
        distance = np.linalg.norm((public-public[i])/width,axis=1)
        distance[[j for j,v in enumerate(source) if v["index"][0]==r["index"][0]]] = np.inf
        j = int(np.argmin(distance))
        plane = experiment.plane(np.array(r["path"]))
        output.append(dict(index=r["index"],active="drive" in test["results"],validation=valid,
                  x=r["f"][0],upper=upper,held=primary["win"],drive=chosen["win"],
                  before=radius(primary),after=radius(chosen),departure=chosen["exit"][2:5],
                  neighbor=source[j]["index"],neighbor_legal=source[j]["base"]["win"],
                  distance=float(distance[j]),read=predictions(r,plane),rebound=r["path"][0][6]))
    groups = dict(practice=[r for r in output if not r["validation"]],
                  validation=[r for r in output if r["validation"]],
                  practice_upper=[r for r in output if not r["validation"] and r["upper"]],
                  validation_upper=[r for r in output if r["validation"] and r["upper"]],
                  prior_win=[r for r in output if r["held"]],
                  validation_lost=[r for r in output if r["validation"] and r["held"] and not r["drive"]])
    report = {name:summarize(rows) for name,rows in groups.items()}
    save(OUT,files,rows=output,groups=report,neighborhood=families(profile),width=width.tolist())


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
