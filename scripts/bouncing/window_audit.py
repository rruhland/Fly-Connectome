"""Offline evaluation of public response estimates on held synthetic targets."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_fall import approach
from .equilibrium_score import LOADS,PROFILES,CHANGED,TRANSFER
from .load_score import Loaded,LoadDrive
from .plate_score import DT,Drive


def curve(body,step,vertical):
    """Local vertical component on a resting synthetic drive, in m/s."""
    drive = (LoadDrive if isinstance(body,Loaded) else Drive)(np.zeros(5),body)
    drive.issue(0.,np.r_[0.,step,0.])
    out = []
    for i in range(60):
        drive.advance(i*DT)
        out.append(drive.velocity[1:4]@vertical)
    return np.array(out)


def timing(row,body):
    """Compare a held hypothetical lift at activation with time to first impact.

    Preserve the recorded impact time. This tests driveline sensitivity only,
    without resimulating the ball, grip rotations or a changed contact time.
    """
    actual = curve(body,row["probe"],row["vertical"])
    result = dict(ms=None,actual=actual[9::10],estimates=row["predictions"],mark=row.get("approach"),
                  available=None,up=None,first_packet=None)
    if row["at"] is None or not row["hits"]:
        return result
    first = row["hits"][0]
    ms = result["ms"] = first["ms"]-row["at"]
    result["up"] = first["speed"]>.01
    if row["arrivals"]:
        time,ticks,_ = row["arrivals"][0]
        if time<ms:
            result["first_packet"] = time+ticks*1000/60-ms
    tick = round(ms/(1000*DT))
    if tick<=len(actual):
        result["available"] = float(actual[tick-1]) if tick>0 else 0.
    return result


def read(data):
    profiles = {**CHANGED,**TRANSFER} if data["transfer"] else {**LOADS,**PROFILES}
    return [[timing(row["prior"],profiles[name]) for row in case["rows"]]
            for name,case in data["cases"].items()]


def scores(rows):
    if not rows:
        return None
    actual = np.array([r["actual"] for r in rows])
    estimates = {k:np.array([r["estimates"][k] for r in rows]) for k in rows[0]["estimates"]}
    mae = {k:round(float(1000*np.mean(abs(pred-actual))),2) for k,pred in estimates.items()}
    return dict(n=len(rows),mae_mm_s=mae)


def projections(rows):
    result = {}
    for name in ("pair_ms","fall_ms"):
        errors = [r["mark"][name]-r["ms"] for r in rows if r["mark"] and r["mark"][name] is not None]
        if errors:
            result[name] = dict(n=len(errors),mae_ms=round(float(np.mean(np.abs(errors))),1),
                                bias_ms=round(float(np.mean(errors)),1))
    return result


def report(panels):
    groups = [group for panel in panels for group in panel]
    rows = [r for group in groups for r in group]
    available = [r for r in rows if r["available"] is not None]
    paired = [r for r in available if r["first_packet"] is not None]
    return dict(all=scores(rows),first=scores([g[0] for panel in panels for g in panel[1:]]),
                second=scores([g[1] for panel in panels for g in panel[1:] if len(g)>1]),
                later=scores([r for g in groups for r in g[2:]]),
                observed=len(available),after_impact=sum(r["ms"]<=0 for r in available),
                projections=projections(available),
                median_lead_ms=float(np.median([r["ms"] for r in available])) if available else None,
                packets=len(paired),median_raw_error_ms=round(float(np.median(
                    [r["first_packet"] for r in paired])),2) if paired else None,
                both=sum(r["up"] and r["available"]>.01 for r in available),
                probe_only=sum(not r["up"] and r["available"]>.01 for r in available),
                actual_only=sum(r["up"] and r["available"]<=.01 for r in available),
                neither=sum(not r["up"] and r["available"]<=.01 for r in available))


def archive(data):
    """Timing proxies on old logs. Camera stamps are host times, not shutter times."""
    t = data["active"]
    if t is None:
        return None
    rows = [r for r in data["exchanges"] if r["sampled"]>=t]
    if not rows:
        return None
    q = np.array([r["q"][1:4] for r in rows])
    elapsed = np.array([r["sampled"]-t for r in rows])
    moved = np.flatnonzero(np.max(abs(q-q[0]),axis=1)>np.deg2rad(.13))
    first = None if not len(moved) else round(1000*elapsed[moved[0]])
    return dict(approach=approach(data["samples"],data["center"],t),first_change_ms=first,
                observed_ms=round(1000*elapsed[-1]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    if len(args.paths)==1 and args.paths[0].is_dir():
        result = [archive(json.loads(p.read_text())) for p in sorted(args.paths[0].glob("*.json"))]
    else:
        result = report([read(json.loads(p.read_text())) for p in args.paths])
    print(json.dumps(result,indent=2))
