"""CL2110. Award deltas, robustness and motion from saved histories only."""
from pathlib import Path
import sys

import numpy as np

from . import high_crown110_probe as audit
from .high_crown110_probe import ROOT, ROLES, checked, save, fit


def scores(rows):
    legal = {}
    for role in ROLES:
        samples = [r["results"].get(role,r["results"]["held"]) for r in rows]
        mask = np.array([r["checks"] for r in samples], bool)
        assert mask.shape==(len(rows),7,2)
        legal[role]=mask[:,:,1]
    stats = {}
    original = legal["held"]
    for role, matrix in legal.items():
        stable = matrix.all(1)
        stats[role] = dict(nominal=int(matrix[:,0].sum()), stable=int(stable.sum()),
                            checks=int(matrix.sum()), rescued=int((~original[:,0]&matrix[:,0]).sum()),
                            displaced=int((original[:,0]&~matrix[:,0]).sum()),
                            lost_stable=int((original.all(1)&~stable).sum()),
                            lost_checks=int((original&~matrix).sum()))
    estimates = [r["prediction"] for r in rows]
    late = [r for r in rows if r["signal"] is not None]
    def millimeters(x):
        return float(np.mean(np.abs(x))*1000) if len(x) else None
    return dict(n=len(rows), scores=stats,
                early=millimeters([p["early"]-p["actual"] for p in estimates if p["early"] is not None]),
                late=millimeters([r["signal"]["height"]-r["prediction"]["actual"] for r in late]),
                assessed=len(late),lead=float(np.median([r["prediction"]["lead"] for r in late])) if late else None,
                fired=sum("learned" in r["results"] for r in rows),
                unique=sum(r["new"] for r in rows))


def profile(rows):
    distinct = list(fit.distinct(rows))
    groups = {}
    for k,name in enumerate(("rim","net")):
        subset = [r for r in distinct if (r["signal"] or {}).get("kind")==k]
        if subset:
            groups[name]=scores(subset)
    return dict(all=scores(rows),distinct=scores(distinct),groups=groups)


def live(raw, files):
    from . import rival_reply45_score as judge
    files.update([Path(judge.__file__), Path(judge.metrics.__file__)])
    samples = []
    for r in raw:
        labels = {k:judge.extract(v) for k,v in r["results"].items()}
        samples.append(dict(index=r["index"], actions=labels, at=r["change"], kind=(r["signal"] or {}).get("kind")))
    def summary(rows):
        return {role:judge.compare(rows,role) for role in ("stock","learned")}
    def movement(role, approach):
        points = []
        for r in raw:
            n = min(y["ticks"] for y in r["results"].values())
            if approach:
                n = min(n,r["n"])
                for result in r["results"].values():
                    hit = result["first"]["near_contact"]
                    if hit:
                        n = min(n,hit["step"]-result["start_at_cue"])
            y = r["results"][role]
            points.append(dict(actions=y["action"][:n-1],obs=y["obs"][:n]))
        return judge.metrics.motion([dict(points=points)])
    return dict(samples=samples,all=summary(samples),
            approach={k:movement(k,True) for k in ("stock","learned")},
            continuation={k:movement(k,False) for k in ("stock","learned")})


def gate(table,report):
    held = report["all"]["stock"]
    learned = report["all"]["learned"]
    a = report["approach"]
    scores = table["all"]["scores"]
    return dict(gain=learned["net"][0]>0,
                kept=learned["exposure_losses"][0]==0,
                robust=scores["learned"]["stable"]>=scores["held"]["stable"],
                successor=learned["paired_successor"]>=0,
                omit_best=learned["after_best"][2]>0,
                answered=learned["totals"]["reply"]==learned["totals"]["current"],
                substitutions=learned["totals"]["fallback"]<=held["totals"]["fallback"],
                clear=learned["totals"]["stopped"]==0,
                pressure=learned["pressure_ok"],
                motion=a["learned"]["measured"]["jerk"]<=1.10*a["stock"]["measured"]["jerk"])


def report():
    files = {Path(__file__),Path(audit.__file__),Path(fit.__file__)}
    data = [checked(path,files) for path in (audit.TRAIN, audit.motor.MODEL, *audit.FILES.values())]
    practice, transfer = [item["rows"] for item in data[-2:]]
    history = dict(practice=profile(practice), transfer=profile(transfer),
                   recent=profile([r for r in practice if r["index"][0]=="recent"]))
    reached = checked(ROOT/"reach.json",files)
    data.append(reached)
    flagged = [r for r in reached["rows"] if r["index"][0]=="new" and r["kind"]==0]
    diagnostic = dict(count=len(flagged),
        span_mm=[1000.*r["near"] for r in flagged], best_mm=[1000.*r["best"] for r in flagged],
        shoulder_requested_mrad=1000.*np.median([r["integral"][1] for r in flagged]),
        shoulder_effect_mrad=1000.*np.median([r["q"][1] for r in flagged]),
        gap_mm=np.median([r["improvement_mm"] for r in flagged]),
        path_error_mm=np.median([r["aligned_mm"] for r in reached["rows"]]))
    branches = {}
    for name,key in (("recent","recent"),("new","transfer")):
        rows = checked(ROOT/f"live-{name}.json.gz",files)
        data.append(rows)
        arms = live(rows["rows"],files)
        arms["checks"] = gate(history[key],arms)
        branches[key] = arms
        for role, base in (("stock","held"),("learned","learned")):
            totals = arms["all"][role]["totals"]
            assert totals["current"] == history[key]["all"]["scores"][base]["nominal"]
        print(key,arms["checks"],arms["all"]["learned"]["net"],flush=True)
    save(ROOT/"summary.json",files,history=history,live=branches,reach=diagnostic,
         upstream_cpu=sum(item["cpu"] for item in data))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    report()
