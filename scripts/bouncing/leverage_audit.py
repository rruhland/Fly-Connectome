"""Compare paired drops, or inspect allocations on recorded joint histories offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_leverage import shares
from scripts.continual.bounce_window import Window
from .label_audit import paired
from .pitch_score import assisted


def archive(data,arm):
    """Start each old trace without a response prior. Never regenerate actions."""
    if data["active"] is None:
        return []
    home = np.asarray(data["home"])
    body = Window(home,np.asarray(data["limits"]),arm.tangent(home))
    observations = []
    for row in data["exchanges"]:
        if row["sampled"]<data["active"]:
            continue
        body.observe(row["q"][:5],row["ref"][:5])
        observations.append(dict(ms=round(1000*(row["sampled"]-data["active"])),
                                 measured=body.measured.round(3).tolist(),
                                 allocation=shares(body,"weak").round(3).tolist()))
        if not row["wrote"]:
            break
        body.acknowledge(row["issued"][:5])
    return observations


def report(panels):
    """Count all attempted drops, including failures to acquire or return."""
    rows = [(panel["transfer"],i,row) for panel in panels for case in panel["cases"].values()
            for i,row in enumerate(case["rows"])]
    # Confirmation and camera-turn panels carry fewer control conditions.
    common = set.intersection(*(set(row) for _,_,row in rows))
    result = {}
    for k in rows[0][2]:
        if k not in common:
            continue
        trials = [row[k] for _,_,row in rows]
        hits = [len(assisted(r)) for r in trials]
        ok = [bool(r["settled"]) and h>=2 for r,h in zip(trials,hits)]
        speed = [r["hits"][1]["speed"] for r in trials if len(r["hits"])>1]
        result[k] = dict(n=len(rows),acquired=sum(r["acquired"] for r in trials),
                         triggered=sum(r["trigger"] for r in trials),
                         up=sum(bool(r["hits"]) and r["hits"][0]["speed"]>.01 for r in trials),
                         settled=sum(bool(r["settled"]) for r in trials),assisted=sum(hits),
                         repeat=sum(ok),triple=sum(h>=3 for h in hits),
                         early=sum(v for v,(_,i,_) in zip(ok,rows) if i<2),
                         changed=sum(v for v,(change,_,_) in zip(ok,rows) if change),
                         second_n=len(speed),
                         second_mm_s=round(float(np.median(speed))*1000,1) if speed else None)
        if k!="prior":
            result[k]["vs_prior"] = paired(panels,k,"prior")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    if len(args.paths)==1 and args.paths[0].is_dir():
        from .plate_score import CL694, HOME, build
        arm = build(CL694(),HOME,"reset")[0].motor.__self__.player.arm
        result = [archive(json.loads(path.read_text()),arm)
                  for path in sorted(args.paths[0].glob("*.json"))]
    else:
        result = report([json.loads(path.read_text()) for path in args.paths])
    print(json.dumps(result,allow_nan=False,indent=2))
