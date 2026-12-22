"""Body 13. Test online predictions of the next descending ball offset."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_impact import pair
from scripts.continual.bounce_mount import Mounted
from scripts.continual.bounce_return import ReturnFit, follow
from .control_score import build
from .impact_capture import CACHE, PANELS, REPEAT
from .learner import CL694

ROOT = Path("artifacts/real_bouncing/body13")


def observe(model,data,fits,*,legacy=False):
    policy,_ = build(model,np.asarray(data["home"]),"reset")
    arm = Mounted(policy.motor.__self__.player.arm,data["roll"])
    return follow(data,arm,fits,frozen=("frozen","fixed_feedback"),legacy=legacy)


def train(model,root=CACHE,*,legacy=False):
    fits = {mode:ReturnFit(mode) for mode in ReturnFit.SIZE}
    for seed in range(473,477):
        data = json.loads((root/"public"/f"fresh-{seed}.json").read_bytes())
        observe(model,data,fits,legacy=legacy)
    fits["frozen"] = deepcopy(fits["full"])
    fits["fixed_feedback"] = deepcopy(fits["feedback"])
    fits["cold"] = ReturnFit()
    fits["cold_feedback"] = ReturnFit("feedback")
    return fits


def grade(records,events,truth):
    points = [r["point"] for r in records]
    matches = list(pair(points,truth))
    lead = [round(1000*(t-points[i].issued),2) for i,(t,_) in matches]
    radii,errors,labels,timing = [],{},[],[]
    for i,(_, (stamp,offset)) in matches:
        row = records[i]
        radii.append(round(1000*float(np.linalg.norm(offset)),3))
        def error(x):
            return round(1000*float(np.linalg.norm(x-offset)),3)
        for name,value in row["predictions"].items():
            errors.setdefault(name,[]).append(error(value))
        if row["label"] is not None:
            t,p = row["label"]
            timing.append(round(1000*(t-stamp),2))
            labels.append(error(p))
    return dict(forecasts=len(points),rises=len(events),crossings=len(truth),
                labels=sum(r["label"] is not None for r in records),
                late=sum(any(t<=p.issued and abs(t-p.contact)<=.045 for t,_ in events) for p in points),
                lead_ms=lead,radius_mm=radii,optical_mm=labels,optical_ms=timing,errors_mm=errors)


def score(panel,first,model,prior,destination,root=CACHE,*,length=6,legacy=False):
    rows = []
    for role in ("fresh","carry"):
        fits = deepcopy(prior)
        for seed in range(first,first+length):
            name = f"{role}-{seed}.json"
            data = json.loads((root/"public"/name).read_bytes())
            start = fits["full"].count
            if not legacy:
                fits["reset"] = deepcopy(prior["full"])
            records = observe(model,data,fits,legacy=legacy)
            events = json.loads((root/"evaluator"/name).read_bytes())
            truth = json.loads((root/"return_truth"/name).read_bytes())
            row = grade(records,events,truth)
            assert fits["full"].count==start+row["labels"]
            rows.append(dict(seed=seed,role=role,trained_on=start,**row))
    destination.mkdir(parents=True,exist_ok=True)
    (destination/f"{panel}.json").write_bytes((json.dumps(rows,allow_nan=False,indent=2)+"\n").encode())
    return rows


def report(rows,reference="full"):
    print({k:sum(r[k] for r in rows) for k in ("forecasts","rises","crossings","labels","late")})
    for k in ("lead_ms","radius_mm","optical_mm","optical_ms"):
        v = [x for r in rows for x in r[k]]
        if v:
            print(k,len(v),round(float(np.mean(v)),3),np.percentile(v,[0,50,100]).round(3))
    matched = [r for r in rows if r["lead_ms"]]
    for name in matched[0]["errors_mm"]:
        means = []
        for part in (matched,[r for r in matched if r["seed"]%100<=2],
                     [r for r in matched if r["seed"]%100>2]):
            means.append(round(float(np.mean([v for r in part for v in r["errors_mm"][name]])),3))
        delta = np.array([np.mean(r["errors_mm"][name])-np.mean(r["errors_mm"][reference])
                          for r in matched])
        print(name,*means,int(sum(delta>0)),int(sum(delta<0)),
              round(float((delta.sum()-delta.max())/(len(delta)-1)),3))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat",action="store_true")
    parser.add_argument("--legacy",action="store_true",help="Reproduce original label pairing")
    parser.add_argument("--switch",action="store_true")
    parser.add_argument("--export-prior",type=Path)
    args = parser.parse_args()
    if args.switch and (args.legacy or args.repeat):
        parser.error("Switch uses the revised forecasts and its own releases")
    model = CL694()
    prior = train(model,legacy=args.legacy)
    if args.export_prior:
        from .impact_memory import encode
        args.export_prior.write_bytes((json.dumps(encode(prior["full"]),indent=2)+"\n").encode())
        raise SystemExit
    print("development labels",prior["full"].count,flush=True)
    panels = REPEAT if args.repeat else {k:v for k,v in PANELS.items() if k!="dev"}
    root = (ROOT if args.legacy else ROOT/"revised")/("repeat" if args.repeat else "screen")
    if args.switch:
        from .return_switch import ORDERS
        panels = {k:v[0] for k,v in ORDERS.items()}
        root = ROOT/"switch"
    report([r for k,v in panels.items() for r in score(k,v,model,prior,root,
            length=8 if args.switch else 6,legacy=args.legacy)])
