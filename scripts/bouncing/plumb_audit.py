"""Evaluate saved leveling measurements or simulated CL694 panels without motor access."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_plumb import descent, observe, transverse
from .label_audit import paired
from .unwind_audit import report


def archived(record):
    """Read one ordinary practice record. Lens metadata only scores an older fit."""
    shapes = dict(record.get("table_outlines",[]))
    rows = [(s["stamp"],m[1],m[0],shapes.get(s["stamp"]))
            for s,m in zip(record["samples"],record["marks"],strict=True)]
    enc = [(x["sampled"],x["q"]) for x in record["exchanges"]]
    active = record["active"]
    line = descent([(t,x) for t,x,_,_ in rows],active)
    observation = observe(rows,active,enc)
    result = dict(outlines=len(shapes),line=line is not None,survey_difference_deg=None,
                  projected_tilt_deg=None,drift_deg=None,orientation=None)
    if observation:
        result["projected_tilt_deg"] = float(np.degrees(observation["error"]))
        if observation["axis"] is not None:
            result["orientation"] = observation["axis"].tolist()
        if observation["drift"] is not None:
            result["drift_deg"] = float(np.degrees(observation["drift"]))
    if line and record.get("lenses"):
        up = np.asarray(record["lenses"][0]["rotation"])[:,2]
        result["survey_difference_deg"] = round(float(np.rad2deg(
            np.arcsin(np.clip(transverse(line)@up,-1.,1.)))),3)
    return result


def stats(panels):
    """Keep whole drive histories intact, including failed drops."""
    for k,metrics in report(panels).items():
        pairs = paired(panels,k,"prior")
        wins = pairs["counts_wins_losses"].values()
        rows = [r[k] for p in panels for case in p["cases"].values() for r in case["rows"]]
        readings = [abs(r["reading"]-r["truth"]) for r in rows if r["reading"] is not None]
        axes = [np.degrees(np.arccos(np.clip(np.dot(r["axis"],r["orientation"]),-1.,1.)))
                for r in rows if r["axis"] is not None]
        def middle(values):
            return round(float(np.median(values)),3) if values else None
        yield dict(role=k,**{name:metrics[name] for name in (
                   "n","acquired","triggered","settled","up","assisted","repeat","early",
                   "changed","triple_return","edge")},
                   gained=sum(x[1] for x in wins),lost=sum(x[2] for x in wins),
                   without_best=pairs["without_best"],
                   adjusted=sum(bool(np.linalg.norm(r["applied"])>.1) for r in rows),
                   tilt_deg=round(float(np.mean([r["tilt"] for r in rows])),3),
                   readings=len(readings),tilt_error_med=middle(readings),
                   axes=len(axes),axis_error_med=middle(axes),
                   axis_over_45=sum(bool(x>45.) for x in axes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path,nargs="+")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--practice",action="store_true")
    args = parser.parse_args()
    data = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if args.practice:
        print(json.dumps(list(map(archived,data)),indent=2,allow_nan=False))
        return
    if not args.out:
        print(json.dumps(list(stats(data)),indent=2,allow_nan=False))
        return
    rows = []
    for panel in sorted(data,key=lambda p:p["first"]):
        keys = ("study","first","count","fps","recorded","reverse","transfer")
        rows.extend(dict({k:panel[k] for k in keys},**r) for r in stats([panel]))
    with args.out.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
