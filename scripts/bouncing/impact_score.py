"""Body 11. Freeze forecasts before any same-drop optical or evaluator labels."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_impact import Impact, approaches, optical, pair
from scripts.continual.bounce_mount import Mounted
from .control_score import build
from .impact_capture import CACHE, PANELS, REPEAT
from .impact_memory import encode
from .learner import CL694

ROOT = Path("artifacts/real_bouncing/body11")


def observe(model,data,window):
    policy,_ = build(model,np.array(data["home"]),"reset")
    arm = Mounted(policy.motor.__self__.player.arm,data["roll"])
    return approaches(data,arm,window=window),arm


def train(model,root=CACHE,*,window=.075):
    predictors = {name:Impact(mode) for name,mode in
                  (("online","full"),("ball","ball"),("feedback","feedback"),("delayed","delayed"))}
    for seed in range(PANELS["dev"],PANELS["dev"]+4):
        data = json.loads((root/"public"/f"fresh-{seed}.json").read_bytes())
        points,arm = observe(model,data,window)
        seen = optical(data,arm)
        for predictor in predictors.values():
            predictor.learn(points,seen)
    predictors["frozen"] = deepcopy(predictors["online"])
    predictors["feedback_frozen"] = deepcopy(predictors["feedback"])
    predictors["cold"] = Impact()
    return predictors


def predict(predictors,model,data,*,window=.075):
    points,arm = observe(model,data,window)
    count = predictors["online"].count
    forecast = {k:p.forecast(points) for k,p in predictors.items()}
    forecast["constant"] = [.16]*len(points)
    forecast["incoming"] = [x.incoming for x in points]
    observed = optical(data,arm)
    for k,p in predictors.items():
        if k not in ("frozen","feedback_frozen"):
            p.learn(points,observed)
    return points,forecast,observed,count


def score(panel,model,prior,root=CACHE,*,window=.075,panels=PANELS,destination=ROOT):
    rows = []
    for role in ("fresh","carry"):
        predictors = deepcopy(prior)
        for j in range(6):
            seed = panels[panel]+j
            name = f"{role}-{seed}.json"
            data = json.loads((root/"public"/name).read_bytes())
            points,predictions,observed,count = predict(predictors,model,data,window=window)
            # Evaluator data are unavailable until all forecasts and learning finish.
            truth = json.loads((root/"evaluator"/name).read_bytes())
            matches = list(pair(points,truth))
            late = sum(any(t<=x.issued and abs(t-x.contact)<=.045 for t,_ in truth) for x in points)
            lead = [round(1000*(t-points[i].issued),2) for i,(t,_) in matches]
            errors = {key:[round(1000*(v[i]-h),3) for i,(_,h) in matches]
                      for key,v in predictions.items()}
            rows.append(dict(seed=seed,role=role,trained_on=count,forecasts=len(points),
                             labels=len(list(pair(points,observed))),rises=len(truth),
                             optical=len(observed),late=late,lead_ms=lead,errors_mm=errors))
    destination.mkdir(parents=True,exist_ok=True)
    (destination/f"{panel}.json").write_bytes((json.dumps(rows,allow_nan=False,indent=2)+"\n").encode())
    return rows


def report(rows):
    leads = [t for row in rows for t in row["lead_ms"]]
    print("coverage",len(leads),{k:sum(r[k] for r in rows) for k in ("forecasts","rises","labels","optical")})
    print("lead ms (min, median, max)",np.percentile(leads,[0,50,100]))
    def errors(name,subset):
        return np.array([abs(v) for row in subset for v in row["errors_mm"][name]])
    base = errors("frozen",rows)
    for name in rows[0]["errors_mm"]:
        x = errors(name,rows)
        means = [round(float(errors(name,subset).mean()),2) for subset in (
            rows,[row for row in rows if row["seed"]%100<=2],[row for row in rows if row["seed"]%100>2])]
        delta = np.array([np.mean(errors(name,[r])-errors("online",[r]))
                          for r in rows if r["lead_ms"]])
        print(name,*means,"frozen <=10 mm",round(float(x[base<=10].mean()),2),
              "wins losses vs online",int((delta<0).sum()),int((delta>0).sum()),
              "online gain without largest",round(float((delta.sum()-max(delta))/(len(delta)-1)),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat",action="store_true")
    parser.add_argument("--export-prior",type=Path,help="Write the public development-only feedback fit")
    args = parser.parse_args()
    repeat = args.repeat
    model = CL694()
    if args.export_prior:
        fit = train(model,window=.046)["feedback"]
        args.export_prior.write_bytes((json.dumps(encode(fit),indent=2)+"\n").encode())
        raise SystemExit
    panels = REPEAT if repeat else {p:s for p,s in PANELS.items() if p!="dev"}
    for window in ((.075,.046) if repeat else (.075,)):
        prior = train(model,window=window)
        print("window",window,"dev examples",prior["online"].count)
        destination = ROOT.parent/"body12"/("early" if window==.075 else "late") if repeat else ROOT
        rows = [r for panel in panels for r in score(panel,model,prior,window=window,
                                                    panels=panels,destination=destination)]
        report(rows)
