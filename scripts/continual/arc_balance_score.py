"""CL1862. Evaluate observed power counts using recorded independent outcomes."""
from collections import Counter
from pathlib import Path
import numpy as np

from . import arc_credit_score as study, arc_balance as sensor

ROOT = Path("artifacts/cl1862_arc_balance")
SOURCE = study.ROOT/"results.json.gz"


def issue(r, stress=False):
    frames = r["detections"]
    q = [(t["obs"]["now"]*1000,t["encoder"],t["stopped"]) for t in r["trace"]]
    def make(**args):
        raw = sensor.observe(frames, q, **args)
        scores = {k:sensor.credit(raw,k) for k in sensor.METHODS}
        return dict(record=raw["regular"], n={k:v[0] for k,v in scores.items()},
                    reason={k:v[1] for k,v in scores.items()})
    item = make()
    if stress:
        item["stress"] = {k:make(**kwargs) for k,kwargs in study.STRESS.items()}
    return item


def metrics(pairs, method, stress=None):
    v, reason, rising, sense = [], [], [], []
    for record in pairs:
        a = record if stress is None else record["stress"][stress]
        v.append([a["n"][method],record["actual"]["n"]])
        reason.append(a["reason"][method])
        for j,(hit,c) in enumerate(zip(a["record"]["segments"][1:],record["actual"]["contacts"])):
            if hit is None:
                continue
            if j<2:
                rising.append(abs(hit["rise"]-c["rise"]*1000.))
            if hit["combined"] is not None:
                sense.append(abs(hit["combined"]-c["speed"])*1000.)
    n, truth = np.array(v).T
    return dict(n=len(v), nominal=n.sum(), actual=truth.sum(), mae=np.mean(abs(n-truth)),
                missing=np.maximum(0,truth-n).sum(), extra=np.maximum(0,n-truth).sum(), stops=Counter(reason),
                opening=np.sum((truth>0)!=(n>0)), pair=np.sum((truth>1)!=(n>1)),
                rise=[len(rising),np.mean(rising)], speed=[len(sense),np.mean(sense)])


def main():
    files = [Path(__file__), ROOT/"PROTOCOL.md", Path(sensor.__file__), Path(study.__file__),
             Path(sensor.arc.__file__), SOURCE]
    prev = study.read(SOURCE)
    assert study.pins(map(Path, prev["pins"]))==prev["pins"]
    groups = {}
    for name,releases in prev["groups"].items():
        cases = []
        for i, scope in enumerate(releases):
            d = {}
            for role in scope:
                path = study.paths(name,i)[role]
                files.append(path)
                r, = study.read(path)
                out = issue(r,role=="ordinary")
                out.update(actual=study.grade(r))
                assert scope[role]["actual"]==out["actual"]
                d[role] = out
            cases.append(d)
        groups[name] = cases
    all_rows = sum(groups.values(), [])
    ordinary = [r["ordinary"] for r in all_rows]
    data = [r[k] for r in all_rows for k in r]
    pairs = [(r["ordinary"],r[k]) for r in all_rows for k in r if k!="ordinary"]
    totals = {scope:{k:metrics(pool,k) for k in sensor.METHODS}
              for scope,pool in (("ordinary",ordinary),("all",data))}
    changes = {k:study.compare(pairs,k) for k in sensor.METHODS}
    stress = {s:{k:metrics(ordinary,k,s) for k in sensor.METHODS} for s in study.STRESS}
    study.write(ROOT/"results.json.gz",files,groups=groups,totals=totals,changes=changes,stress=stress)


if __name__=="__main__":
    main()
