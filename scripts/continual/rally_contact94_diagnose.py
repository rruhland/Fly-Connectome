"""CL2094. Compare shared clocks after the movement has been locked. No actuation."""
from pathlib import Path
from copy import deepcopy
import numpy as np

from . import rally_contact94_transfer as transfer
from .rally_contact94_transfer import ROOT,trial,checked,score

OUTPUT = ROOT/"clocks.json.gz"
model = trial.model


def query(body,public,maps):
    choices = model.views(body,**public)
    outputs = {}
    for clock,s in choices.items():
        out = outputs[clock]=dict(k=s["k"])
        for optical,name in ((False,"prior"),(True,"optical")):
            bank = maps[clock,optical]
            key,sign = model.key(body,s,optical=optical)
            if len(bank.keys)>=100:
                out[name] = bank.predict(key)*[sign,1.]
    return choices,outputs


def learn(body,public,choices,maps):
    target = model.label(body,public["x"],public["q"])
    if target is not None:
        for clock,state in choices.items():
            for optical in (True,False):
                key,sign = model.key(body,state,optical=optical)
                maps[clock,optical].add(key,np.clip(target["error"]*[sign,1.],-.18,.18))
    return target


def stats(rows):
    valid = [r for r in rows if r["target"] is not None and r["hit"] and
             len(r["predictions"])==len(model.WINDOWS)]
    report = dict(n=len(rows),available=len(valid),misses=sum(not r["hit"] for r in rows),
                  losses=sum(not r["won"] for r in rows))
    if not valid:
        return report
    def actual(r):
        return r["target"]["frame"][:2]@r["actual"]["relative"]
    def quantile(values):
        return np.percentile(values,[10.,50.,90.])
    report["distance"] = 1000.*quantile([np.linalg.norm(actual(r)) for r in valid])
    report["label"] = 1000.*quantile([np.linalg.norm(actual(r)-r["target"]["error"]) for r in valid])
    for clock in model.WINDOWS:
        out = report[clock] = {}
        out["lead"] = quantile([r["actual"]["clock"]-r["predictions"][clock]["k"] for r in valid])
        for kind in ("prior","optical"):
            out[kind] = 1000.*quantile([np.linalg.norm(actual(r)-r["predictions"][clock][kind]) for r in valid])
        selected = [r for r in rows if clock in r["predictions"] and
                    np.linalg.norm(r["predictions"][clock]["optical"])>.050]
        out.update(flags=len(selected),flagged_losses=sum(not r["won"] for r in selected),
                   flagged_misses=sum(not r["hit"] for r in selected))
    return report


def run():
    files={Path(__file__)}
    matched=checked(transfer.TEST,files)
    look={tuple(r["index"]):r for r in matched["rows"]}
    body=trial.archive.ingredients(files)
    warm={(clock,uses):model.Map() for clock in model.WINDOWS for uses in (True,False)}
    for panel in trial.DEV:
        for _,public,*_ in trial.streams(panel,files):
            learn(body,public,model.views(body,**public),warm)
    rows=[]
    for panel in (*trial.TRANSFER,"diagnosis"):
        maps=deepcopy(warm)
        for meta,public,*_ in trial.streams(panel,files):
            choices,answers=query(body,public,maps)
            record=look.pop(tuple(meta["index"]),None)
            if record is not None:
                issue=record["issued"]["carry"]
                if issue is not None:
                    np.testing.assert_allclose(issue["estimate"],answers["closure"]["optical"],
                                               atol=1.e-8,rtol=0.)
                else:
                    assert "closure" not in answers
            target=learn(body,public,choices,maps)
            rows.append(dict(**meta,f=public["f"],target=target,predictions=answers))
    assert not look
    results={}
    for panel in ("transfer","diagnosis"):
        part=[r for r in rows if (r["index"][0]=="diagnosis")== (panel=="diagnosis")]
        groups=results[panel]={}
        filters = {"all":lambda r:True,
                   "opening":lambda r:r["branch"]=="opening",
                   "later":lambda r:r["branch"]!="opening",
                   "center":lambda r:abs(r["f"][0])<=.15,
                   "descending":lambda r:r["f"][5]<-.35,
                   "high":lambda r:r["f"][1]>=1.18,
                   "rim":lambda r:r["actual"] is not None and np.linalg.norm(r["actual"]["relative"])>.070}
        for name,select in filters.items():
            groups[name]=stats([r for r in part if select(r)])
        print(panel,groups["all"])
    trial.save(OUTPUT,files,groups=results,rows=rows)


if __name__=="__main__":
    run()
