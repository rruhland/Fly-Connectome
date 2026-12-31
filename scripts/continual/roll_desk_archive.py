"""CL2009. Read the published numerical extract from a fixed local Git object."""
import csv
from dataclasses import asdict
from hashlib import sha256
from math import atan,degrees,radians
from pathlib import Path
import subprocess

import numpy as np

from . import roll_desk as sensor

ROOT = Path("artifacts/cl2009_roll_desk")
SOURCE = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"
METHODS = ("carry","zero","first","latest","wrong","constant")


def read():
    raw = subprocess.check_output(["git","show",SOURCE])
    rows = list(csv.DictReader(raw.decode("utf8").splitlines()))
    assert len(rows)==225 and sorted({int(v["id"]) for v in rows})==list(range(51,59))
    return rows,sha256(raw).hexdigest()


def marks(rows,strict):
    # The observer flags are deliberately omitted.
    for row in rows:
        if row["face"]!="1" or not row["dx_r"] or not row["gap_r"]:
            continue
        if strict and not (row["ball_radius_ratio"] and .65<float(row["ball_radius_ratio"])<1.45):
            continue
        yield sensor.Mark(float(row["frame_ms"])*.001,float(row["read_ms"])*.001,
                          float(row["dx_r"]),float(row["gap_r"]))


def predict(points,memory):
    items = memory.slopes
    slopes = dict(carry=memory.slope,zero=0.,first=items[0] if items else 0.,
                  latest=items[-1] if items else 0.,wrong=-memory.slope)
    curves = {k:sensor.forecast(points,v) for k,v in slopes.items()}
    p = points[-1]
    curves["constant"] = sensor.Curve(p.read,p.stamp,p.dx,0.,0.)
    return curves


def residuals(marks):
    if len(marks)<5:
        return None
    t = np.array([p.stamp for p in marks])
    y = np.array([(p.dx,p.gap) for p in marks])
    A = np.vander(t-t.mean(),3)
    residual = y-A@np.linalg.lstsq(A,y,rcond=None)[0]
    return dict(errors=residual.tolist(),rms=np.sqrt(np.mean(residual**2,axis=0)).tolist())


def replay(rows,strict=False,rotation=0.):
    memory = sensor.Apparent()
    result = []
    for index in range(51,59):
        episode = sensor.Descent()
        curves = None
        prior = memory.slope
        angle = radians(rotation) if 53<=index<=56 else 0.
        samples = [r for r in rows if int(r["id"])==index]
        for mark in marks(samples,strict):
            if episode.append(mark.rotated(angle)):
                break
            if len(episode.marks)==3:
                curves = predict(episode.marks,memory)
        flight = episode.flight
        row = dict(id=index,rotation=degrees(angle),n=len(flight),prior=prior,
                   residuals=residuals(flight),available=bool(curves),previous=len(memory.slopes))
        if curves and len(flight)>3 and flight[-1].read>curves["carry"].read:
            target = flight[-1]
            row.update(target=asdict(target),issued={k:asdict(v) for k,v in curves.items()},
                       errors={k:abs(v.at(target.stamp)-target.dx) for k,v in curves.items()},
                       lead_ms=(target.read-curves["carry"].read)*1000)
        row["updated"] = memory.update(episode)
        row["after"] = memory.slope
        row["apparent_deg"] = -degrees(atan(memory.slope)) if memory.slopes else None
        result.append(row)
    return result


def score(rows):
    scored = [r for r in rows if "errors" in r]
    later = [r for r in scored if r["id"]>51]
    later_stats = {}
    for method in METHODS:
        diffs = [r["errors"][method]-r["errors"]["carry"] for r in later]
        if diffs:
            later_stats[method] = dict(mae=float(np.mean([r["errors"][method] for r in later])),
                wins=sum(x>1.e-9 for x in diffs),losses=sum(x< -1.e-9 for x in diffs),
                least_total_gain=sum(diffs)-max(diffs))
    return dict(n=len(scored),later=len(later),stats=later_stats,
                updates=sum(r["updated"] for r in rows) if rows and "updated" in rows[0] else None,
                records=rows)


def report():
    rows,digest = read()
    results = {name:score(replay(rows,strict,rot)) for name,strict,rot in
               (("native",False,0.),("strict",True,0.),("plus",False,5.),("minus",False,-5.))}
    return dict(source=SOURCE,sha256=digest,n=len(rows),columns=list(rows[0]),cases=results)


def windows(rows):
    """Additional timing check. Emit every consecutive three-mark forecast."""
    memory = sensor.Apparent()
    answers = []
    for i in range(51,59):
        episode = sensor.Descent()
        predictions = []
        for p in marks([r for r in rows if int(r["id"])==i],False):
            if episode.append(p):
                break
            if len(episode.marks)>=3:
                predictions.append(predict(episode.marks[-3:],memory))
        if episode.flight:
            goal = episode.flight[-1]
            for j,curves in enumerate(predictions):
                if curves["carry"].read>=goal.read:
                    continue
                answers.append(dict(id=i,start=j,read=curves["carry"].read,
                    errors={k:abs(v.at(goal.stamp)-goal.dx) for k,v in curves.items()}))
        memory.update(episode)
    def at_start(records):
        return [next(v for v in records if v["id"]==i) for i in sorted({v["id"] for v in records})]
    return {**{str(j):score([v for v in answers if v["start"]==j]) for j in range(4)},
            "activation":score(at_start([v for v in answers if v["read"]>=0.]))}
