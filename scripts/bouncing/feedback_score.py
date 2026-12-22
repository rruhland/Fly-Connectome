"""Body 09. Aggregate-only fault replay on existing LeLab retarget samples."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_feedback import Feedback
from scripts.continual.bounce_servo import AXES, DEG
from .retarget_score import candidate, observations


def radians(raw):
    return np.deg2rad(np.array([raw[j] for j in AXES])*DEG)


def triple(row):
    if not candidate(row) or any(row["profile"].get(j,{}).get("goal_raw")!=row["targets"][j]
                                 for j in AXES):
        return None
    seq = list(observations(row))
    for (s,a),(t,b),(u,c) in zip(seq,seq[1:],seq[2:]):
        if .045<=t-s<=.115 and .045<=u-t<=.115:
            return tuple(map(radians,(row["targets"],a,b,c)))
    return None


def score(source):
    groups = defaultdict(list)
    for row in source:
        data = triple(row)
        if data is None:
            continue
        ref,a,b,c = data
        observer = Feedback()
        observer.observe(a,ref)
        observer.observe(b,ref)
        close = np.rad2deg(max(abs(c-b)))<=1.2 and np.rad2deg(max(abs(ref-b)))<=2.
        for sign in (0,-1,1):
            for j in range(5):
                x = c.copy()
                x[j] += np.deg2rad(sign*34*DEG)
                test = deepcopy(observer)
                pred = test.observe(x,ref)[j]
                last = observer.last[j] if test.mask[j] else x[j]
                errors = np.rad2deg(abs(np.array([x[j],last,pred])-c[j]))
                for name in (["all","close"] if close else ["all"]):
                    mode = "spike" if sign else "original"
                    groups[f"{name}/{mode}"].append((test.mask[j],*errors))
    results = {}
    for key,rows in sorted(groups.items()):
        changed,raw,last,learned = np.array(rows).T
        results[key] = dict(n=len(rows),adjusted=int(changed.sum()),
            worse=int(np.sum(learned>raw+1.e-8)),
            mae_deg=dict(raw=round(float(raw.mean()),5),last=round(float(last.mean()),5),
                         learned=round(float(learned.mean()),5)))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions",type=Path)
    with parser.parse_args().actions.open(encoding="utf-8-sig") as f:
        print(json.dumps(score(map(json.loads,f)),indent=2,allow_nan=False))
