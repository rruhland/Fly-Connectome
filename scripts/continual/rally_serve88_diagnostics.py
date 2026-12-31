"""CL2088. Descriptive checks on the first 96 records after the opening lock."""
from pathlib import Path
import numpy as np

from . import rally_serve88_score as score
from .rally_serve88_score import source, history, trial, ROOT, INITIAL

REPORT = ROOT/"prior.json"


def audit():
    files = {Path(__file__)}
    source.checked(INITIAL,files)
    model = trial.deploy.load(files)
    prior = trial.pre.prior
    bank = trial.fit.archive.bank()
    views = []
    for i,g in enumerate(history.read(trial.fit.archive.PRACTICE)["games"]):
        p,r = g["points"][0],g["requests"][0]
        x = next((o[1] for o in p["obs"][:r["tick"]] if prior.rising(o[1])),None)
        if x is not None:
            views.append(dict(i=i,features=prior.features(x)))
    initial = history.read(trial.RESULT)
    cases = []
    for row in initial["rows"]:
        if row["onset"]==row["inbound"]:
            continue
        p,_,cue = source.offer(source.read(*row["index"],files))
        home = np.array(p["obs"][0][3])
        x = p["obs"][row["onset"]][1]
        assert prior.rising(x)
        shift = prior.features(x)@model.projection
        z = trial.live.prior.motor.code(None,bank,home,np.array(row["f"]),home,"rear")
        asked = (z[:5]-home)[[0,4]]
        v = score.resolved(row,"student")
        before = v["pre"]
        at = (row["inbound"] if row["inbound"] is not None else cue)-row["begin"]
        delta = (np.array(initial["limits"])[0]*np.sum(before[:at],axis=0))[[0,4]]
        cases.append(dict(index=row["index"],raw=shift,asked=asked,remaining=delta,
                          aligned=shift[0]*asked[0]>0.,carried=abs(delta[0])>.001))
    overlaps = []
    for row in history.read(score.shadow.OUTPUT)["rows"]:
        if not row["overlap"]:
            continue
        record = history.read(ROOT/("observed-%s-%d.json.gz"%tuple(row["index"])))["record"]
        award = [e["step"] for e in record["events"] if e["kind"]=="legal_return" and e["side"]==1]
        req = record["requests"]
        overlaps.append(dict(index=row["index"],opening=req[0]["tick"],credited=award[1],
                             next_cue=req[1]["tick"] if len(req)>1 else None,
                             times=[[o["start"]/8.,o["end"]/8.] for o in row["overlap"]]))
    source.save(REPORT,files,training=views,exposures=cases,overlap=overlaps)
    print(len(views),len(cases),sum(c["aligned"] for c in cases),
          [c["index"] for c in cases if c["carried"]],overlaps)


if __name__=="__main__":
    audit()
