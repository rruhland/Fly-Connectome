"""Compare post-rise retargeting on shared offline scenarios, or inspect saved feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_motion import flat_feedback
from .label_audit import paired
from .pitch_score import assisted
from .residual_score import divergence


def archive(record):
    active = record["active"]
    if active is None:
        return None
    rows = [r for r in record["exchanges"] if r["sampled"]>=active]
    if not rows:
        return None
    goals = np.degrees(np.array([r["issued"][:5] for r in rows])-rows[0]["ref"][:5])
    terminal = record.get("terminal_feedback")
    if terminal and terminal["sampled"]>rows[-1]["sampled"]:
        rows.append(terminal)
    q = np.array([r["q"][:5] for r in rows])
    times = [r["sampled"] for r in rows]
    return dict(flat_feedback_ms=flat_feedback(times,q,goals),
                span_deg=np.degrees(np.ptp(q,axis=0)).round(2).tolist(),
                target_deg=abs(goals).max(axis=0).round(2).tolist())


def repeat(row):
    return bool(row["settled"]) and len(assisted(row))>=2


def changes(rows,key,base):
    leads = dict(gain=[],loss=[],tie=[])
    for row in rows:
        a,b = row[key],row[base]
        t = divergence(a,b)
        if t is None or len(b["hits"])<2 or t<b["hits"][0]["ms"]:
            continue
        label = {1:"gain",-1:"loss",0:"tie"}[repeat(a)-repeat(b)]
        leads[label].append(b["hits"][1]["ms"]-t)
    return {k:dict(count=len(v),median_ms=float(np.median(v)) if v else None)
            for k,v in leads.items()}


def feedback(panels):
    """Compare the post-hold display to synthetic lift capacity, evaluator only."""
    from .equilibrium_score import CHANGED, LOADS, PROFILES, TRANSFER
    result = {k:dict(observed=0,requested=0,flat=0) for k in ("zero","moving")}
    for panel in panels:
        profiles = {**CHANGED,**TRANSFER} if panel["transfer"] else {**LOADS,**PROFILES}
        for name,case in panel["cases"].items():
            for row in case["rows"]:
                m = row["relative"]["motion"]
                if m is None:
                    continue
                for j in range(1,4):
                    group = "zero" if profiles[name].speeds[j]==0 else "moving"
                    result[group]["observed"] += 1
                    result[group]["requested"] += int(m["target_deg"][j]>=1.75)
                    result[group]["flat"] += int(m["flat_feedback_ms"][j] is not None)
    return result


def report(panels,base="prior"):
    groups = [c["rows"] for panel in panels for c in panel["cases"].values()]
    rows = [r for group in groups for r in group]
    if not rows or any(r.keys()!=rows[0].keys() for r in rows):
        raise ValueError("Expected panels with the same roles")
    scores = {}
    for k in rows[0]:
        attempts = [r[k] for r in rows]
        second = [r["hits"][1]["tilt"] for r in attempts if len(r["hits"])>=2]
        scores[k] = dict(attempts=len(rows),activated=sum(bool(r["trigger"]) for r in attempts),
            first_up=sum(bool(r["hits"]) and r["hits"][0]["speed"]>.01 for r in attempts),
            settled=sum(bool(r["settled"]) for r in attempts),
            repeat_return=sum(map(repeat,attempts)),
            first=sum(repeat(g[0][k]) for g in groups),
            first_two=sum(repeat(r[k]) for g in groups for r in g[:2]),
            assisted=sum(len(assisted(r)) for r in attempts),
            triples=sum(len(assisted(r))>=3 for r in attempts),
            tilt_second_deg=round(float(np.median(second)),2) if second else None,
            edge=sum(r["end"]=="edge" for r in attempts),
            paired=paired(panels,k,base),after_first=changes(rows,k,base))
    return scores


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    cli.add_argument("--base",default="prior")
    args = cli.parse_args()
    if len(args.paths)==1 and args.paths[0].is_dir():
        result = [archive(json.loads(p.read_text())) for p in sorted(args.paths[0].glob("*.json"))]
    else:
        panels = [json.loads(p.read_text()) for p in args.paths]
        result = feedback(panels) if panels[0]["study"]=="feedback" else report(panels,args.base)
    print(json.dumps(result,allow_nan=False,indent=2))
