"""CL2094. Chronological public prediction, compared only after the movement."""
from pathlib import Path
import numpy as np

from .rally_contact94_archive import ROOT,model,ingredients,streams,save,DEV,history

AUDIT = ROOT/"audit.json.gz"


def grade(rows):
    def percent(x):
        return None if not x else np.percentile(x,[10,50,90])
    valid = [r for r in rows if r["target"] is not None and r["actual"] is not None]
    comparison = {}
    for r in valid:
        actual = r["actual"]
        true = np.array(r["target"]["frame"])[:2]@np.array(actual["relative"])
        actual["error"] = true
        actual["radius"] = np.linalg.norm(true)
    comparison["labels"] = dict(n=len(valid),
        error=percent([1000.*np.linalg.norm(r["actual"]["error"]-r["target"]["error"]) for r in valid]),
        clock=percent([r["target"]["contact"]-r["actual"]["clock"] for r in valid]))
    for mode in model.WINDOWS:
        records = [r for r in valid if mode in r["predictions"]]
        def score(which):
            error,radius,physical = [],[],[]
            for row in records:
                actual = row["actual"]
                estimate = np.zeros(2) if which=="zero" else row["predictions"][mode][which]
                radius.append(np.linalg.norm(estimate))
                physical.append(np.linalg.norm(estimate-actual["error"]))
                error.append(np.linalg.norm(estimate-row["target"]["error"]))
            high = [r for r,d in zip(records,radius) if d>.060]
            low = [r for r,d in zip(records,radius) if d<=.060]
            return dict(optical=1000.*percent(error),physical=1000.*percent(physical),
                        flagged=len(high),faults=sum(not r["won"] for r in high),
                        remaining=len(low),unflagged=sum(not r["won"] for r in low),
                        rim=sum(r["actual"]["radius"]>.068 for r in high),
                        missed_rim=sum(r["actual"]["radius"]>.068 for r in low))
        comparison[mode] = dict(n=len(records),available=sum(mode in r["predictions"] for r in rows),
            lead=percent([r["actual"]["clock"]-r["predictions"][mode]["k"] for r in records]),
            scores={g:score(g) for g in ("zero","prior","optical")})
    return comparison


def run():
    files = {Path(__file__)}
    body = ingredients(files)
    maps = {(k,a):model.Map() for k in model.WINDOWS for a in (True,False)}
    rows = []
    for panel in DEV:
        for meta,s,*_ in streams(panel,files):
            snapshots = model.views(body,**s)
            predicted = {}
            if panel==DEV[1]:
                for when,v in snapshots.items():
                    predicted[when] = dict(k=v["k"],h=v["h"])
                    for optical in (False,True):
                        key,sgn = model.key(body,v,optical=optical)
                        name = "optical" if optical else "prior"
                        predicted[when][name] = maps[when,optical].predict(key)*[sgn,1.]
            target = model.label(body,s["x"],s["q"])
            if target is not None:
                for when,v in snapshots.items():
                    for optical in (False,True):
                        key,sgn = model.key(body,v,optical=optical)
                        maps[when,optical].add(key,np.clip(target["error"]*[sgn,1.],-.18,.18))
            rows.append(dict(**meta,predictions=predicted,target=target))
        print(panel,len(rows),round(history.cpu(),2),flush=True)
    scores = grade([r for r in rows if r["index"][0]==DEV[1]])
    save(AUDIT,files,rows=rows,scores=scores)
    print(scores)


if __name__=="__main__":
    run()
