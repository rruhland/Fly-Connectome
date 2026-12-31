"""CL1994. All-offer errors, supported changes, false tilt and ambiguity."""
import json
from time import process_time

import numpy as np

from .ready_orientation_practice import ROOT,load
from .ready_orientation_challenge import STILL,MOVING,N,ANGLES

STATIC = ("raw","fixed","one","side","wrist","rim","raw_pair","pair")
DELTA = ("plain","registered","wrist","paired","upright")
ABSOLUTE = ("unanchored","from_side","from_pair","initial","current")


def q(values):
    return np.percentile(values,[0,50,95,100]).tolist() if len(values) else None


def metric(items):
    target = np.array([t for t,v in items])
    seen = np.array([bool(v["seen"]) for t,v in items])
    pred = np.array([v["angle"] if v["seen"] else 0. for t,v in items])
    uncertainty = np.array([v["sigma"] for t,v in items])
    err = pred-target
    absolute = abs(err)
    n = lambda x:int(np.sum(x))
    null = abs(target)<.0001
    good = absolute<=1.
    return dict(n=len(items),used=n(seen),mae=float(absolute.mean()),median=float(np.median(absolute)),
                missing=n(~seen),detected_mae=float(absolute[seen].mean()) if seen.any() else None,
                rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),q=q(absolute),within_one=n(good),
                above_two=n(absolute>2.),worst=float(absolute.max()),zeros=n(null),
                false_two=n((absolute>2.) & null),false_one=n((absolute>1.) & null),
                used_zeros=n(null & seen),wrong_sign=n(pred*target<0.),
                signed=n(pred*target>0.),within_sigma=n((absolute<=uncertainty)&seen),
                within_two_sigma=n((absolute<=2.*uncertainty)&seen),
                newly_correct=n(good & (abs(target)>1.)),displaced=n(~good & (abs(target)<=1.)),
                passes=bool(n(seen)>=.90*len(items) and absolute.mean()<1.))


def compare(rows,target,access,names):
    output = {"zero":metric([(r[target],dict(angle=0.,seen=True,sigma=0.)) for r in rows])}
    for name in names:
        output[name] = metric([(r[target],access(r)[name]) for r in rows])
    return output


def scores(rows,mean):
    def access(r):
        d = r["observed"]
        return dict(d,fixed=dict(d["raw"],angle=d["raw"]["angle"]-mean))
    stats = compare(rows,"true",access,STATIC)
    focus = [r for r in rows if r["observed"]["focal"] is not None]
    stats["focal"] = dict(n=len(focus),
                          error_px=q([abs(r["observed"]["focal"]-r["nominal_f"]) for r in focus]))
    return stats


def motion(rows):
    d = {}
    for name,selected in (("all",rows),("upright",[r for r in rows if r["style"]=="office"]),
                          ("texture",[r for r in rows if r["style"]=="texture"]),
                          ("moving",[r for r in rows if r["shift_mm"]>.01])):
        d[name] = dict(change=compare(selected,"true",lambda r:r["change"],DELTA),
                       absolute=compare(selected,"true_grip",lambda r:r["absolute"],ABSOLUTE),
                       motion_mm=q([r["shift_mm"] for r in selected]),
                       encoders=q([r["encoder"] for r in selected]))
    return d


def ambiguity(data):
    rows = data["rows"]
    assert len(rows)==8
    spin = data["spin"]
    assert len(spin)==36
    same = 0
    for i in range(12):
        group = [v for v in spin if v["index"]==i]
        assert {v["spin"] for v in group}=={-25.,0.,25.}
        same += len({r["hash"] for r in group})==1
    drift = {}
    for speed in (-25.,0.,25.):
        values = [r["drift_mm"] for r in spin if r["spin"]==speed and r["drift_mm"] is not None]
        drift[str(speed)] = dict(n=len(values),motion_mm=q(values))
    return dict(installs=len(rows),changed_pixels=[sum(r["changes"][k] for r in rows) for k in range(2)],
                same_observations=sum(r["first"]==r["second"] for r in rows),
                same_spin_images=same,drift=drift)


def report():
    t0 = process_time()
    rounds = {key:load(key) for key in ("pilot","practice","delivery","ambiguity","static","moving")}
    cost = {k:r["cpu"] for k,r in rounds.items()}
    practice = rounds["practice"]
    bias = np.rad2deg(np.mean([r["raw"]-r["true"] for r in practice["rows"] if r["raw"] is not None]))
    ready = rounds["delivery"]["rows"]
    delivered = {}
    def measured(r):
        raw = r["raw"]
        return dict(raw=raw,fixed=dict(raw,angle=raw["angle"]-bias),one=r["estimated"])
    assert len(ready)==72
    for name,series in (("all",ready),("fixed",[r for r in ready if not r["changed"]]),
                        ("changed",[r for r in ready if r["changed"]])):
        delivered[name] = compare(series,"true",measured,("raw","fixed","one"))
    delivered["cpu_ms"] = q([r["cpu_ms"] for r in ready])
    base = rounds["static"]["rows"]
    assert len(base)==N*len(STILL)*len(ANGLES)
    assert len({(r["index"],r["case"],r["true"]) for r in base})==len(base)
    static = {kind:scores([r for r in base if r["case"]==kind],bias) for kind in STILL}
    moves = rounds["moving"]["rows"]
    assert len(moves)==len(MOVING)*44==len({(r["index"],r["case"]) for r in moves})
    movements = {case:motion([r for r in moves if r["case"]==case]) for case in MOVING}
    cases = ambiguity(rounds["ambiguity"])
    cost["report"] = process_time()-t0
    return dict(practice=practice["summary"],bias=float(bias),delivery=delivered,
                ambiguity=cases,static=static,moving=movements,cost=cost,cpu=sum(cost.values()))


def run():
    summary = report()
    with (ROOT/"summary.json").open("x") as out:
        json.dump(summary,out,allow_nan=False,separators=(",",":"))
        out.write("\n")
    print(summary["cpu"],summary["ambiguity"])


if __name__=="__main__":
    run()
