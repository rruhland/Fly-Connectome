"""Audit image-space drop suggestions against matched simulated placements."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_aim import inclination
from scripts.continual.bounce_desk import blade_reference
from .cadence_audit import audit as timing, verify


def audit(panels):
    """Compare realized release locations, including failed acquisitions."""
    effects = timing(panels)
    trials = [row for p in panels for c in p["cases"].values() for row in c["rows"]]
    for row in trials:
        verify(row,"controls")
        for a,b in (("prior","track"),("prior","straight"),("relative","hint"),("relative","guarded")):
            if b in row and row[a]["xyz"]!=row[b]["xyz"]:
                raise ValueError("Tracker intervention moved the ball")
        if set(("frozen","broken","cold","fresh","hold","reset")) & set(row):
            for role,value in row.items():
                if role!="prior" and any(value[key]!=row["relative"][key]
                                         for key in ("shift","height","xyz")):
                    raise ValueError("Unequal releases in the learning controls")
    for k,result in effects.items():
        rows = [a[k] for a in trials]
        xy = np.array([a["xyz"] for a in rows])*1000
        radial = np.linalg.norm(xy[:,:2],axis=1)
        first = [r["hits"][0]["radial"] for r in rows if r["hits"]]
        result.update(release_mm=round(float(np.median(radial)),2),
                      p90_mm=round(float(np.percentile(radial,90)),2),
                      clearance_mm=round(float(np.median(xy[:,2])-26),2),
                      first_mm=round(float(np.median(first)),2) if first else None,
                      no_contact=len(rows)-len(first),
                      no_ring=sum(a["shift"] is None for a in rows),
                      shifted=sum(abs(a["shift"] or 0.)>1. for a in rows),
                      inner=sum(x<=40 for x in first))
    return effects


def survey(folder):
    """Compare direction estimates with an earlier camera fit, never a learner input."""
    records = [json.loads(r) for r in (folder/"eye0.jsonl").read_text().splitlines()]
    lens = json.loads((folder/"survey.json").read_bytes())["lenses"][0]
    up = np.array(lens["rotation"])[:,2]
    for first in (3900,4325):
        slopes = []
        for j in range(first,first+200,10):
            outlines = []
            for sample in records[j:j+10]:
                if sample[1] is None or not sample[5]:
                    continue
                def distance(d):
                    return np.linalg.norm(np.subtract(sample[1],d[:2]))
                rim = min(sample[5],key=distance)
                if distance(rim)>=8.:
                    continue
                x,y,a,b,angle = rim[:5]
                t = np.deg2rad(angle)
                axes = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
                outlines.append(dict(blade=[x,y],shape=(axes*np.square([a/2,b/2]))@axes.T))
            try:
                blade = blade_reference(outlines)
            except ValueError:
                continue
            direction = up[:2]-up[2]*(blade[:2]-lens["center"])/lens["focal"]
            slope = inclination(blade,outlines)
            if slope is not None:
                slopes.append([slope,-direction[0]/direction[1]])
        if not slopes:
            raise ValueError("No usable survey windows")
        yield dict(first=first,windows=len(slopes),medians=np.median(slopes,axis=0).tolist())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="*")
    cli.add_argument("--survey",type=Path)
    args = cli.parse_args()
    if bool(args.paths)==bool(args.survey):
        cli.error("Choose a survey directory or matched panels")
    result = list(survey(args.survey)) if args.survey else audit([json.loads(p.read_bytes()) for p in args.paths])
    print(json.dumps(result,allow_nan=False,indent=2))
