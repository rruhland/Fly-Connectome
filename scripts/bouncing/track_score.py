"""Replay a private saved camera window, with no LeLab, motor or image access."""
import argparse
import json
from pathlib import Path

import numpy as np

from .cameras import Track
from .adaptive_clock import Adaptive


def summary(values):
    return np.percentile(values,[50,90]).round(2).tolist() if values else None


def analyze(rows):
    track = Track()
    adaptive = Adaptive()
    comparison = []
    hits, errors, estimates = [], [], []
    last, key = None, None
    observed = 0
    for r in rows:
        t = r["stamp"]
        current = r["mode"],r["fast"]
        if last is not None and t <= last:
            raise ValueError("Out-of-order frame")
        if key!=current or (last is not None and t-last>.15):
            track = Track()
            adaptive = Adaptive()
        last,key = t,current
        ball = r["ball"]
        choice,_,diffs = adaptive.observe(t,ball,r.get("blade"))
        if len(diffs)==2:
            comparison.append([*diffs,diffs[choice]])
        before = track.view
        predicted = before.predict(t)
        count = before.contacts
        value = track.sample(t,ball,r.get("blade"))
        if ball is None:
            continue
        observed += 1
        if track.view is before:
            if predicted is not None:
                errors.append(float(np.linalg.norm(predicted-ball[:2])))
            if track.view.contacts>count:
                hits.append(track.view.last_hit)
        if value["state"] is not None:
            estimates.append((t,*value["state"]))
    gaps = np.diff([r["stamp"] for r in rows])
    stats = dict(frames=len(rows),detections=observed,
                 fps=round(1/float(gaps.mean()),2) if len(gaps) else None,
                 frame_gap_ms=summary((1000*gaps).tolist()),
                 forecasts=len(errors),next_error_px=summary(errors),
                 clock_pairs=len(comparison),
                 clock_mae_px=dict(zip(("receipt","fit","adaptive"),
                     np.mean(comparison,axis=0).round(3).tolist())) if comparison else None,
                 level_estimates=len(estimates),reversals=len(hits))
    return stats,hits,estimates


def match(first,second,window):
    """Order-preserving one-to-one nearest candidates within the time window."""
    j = 0
    for row in first:
        while j<len(second) and second[j][0]<row[0]-window:
            j += 1
        if j == len(second):
            return
        while j+1<len(second) and abs(second[j+1][0]-row[0])<abs(second[j][0]-row[0]):
            j += 1
        if abs(second[j][0]-row[0])<=window:
            yield row,second[j]
            j += 1


def report(data):
    table,a,ap = analyze(data["table"])
    arm,b,bp = analyze(data["arm"])
    offset = [1000*abs(u[0]-v[0]) for u,v in match([(x,) for x in a],[(x,) for x in b],.06)]
    discrepancies = []
    for (t,h,v,_),(s,k,w,_) in match(ap,bp,.03):
        if v*w<0:
            continue
        # Compare at the midpoint to cancel first-order acquisition skew.
        discrepancies.append(1000*abs(h-k+.5*(s-t)*(v+w)))
    return dict(table=table,arm=arm,matching_reversals=len(offset),
                reversal_disagreement_ms=summary(offset),paired_heights=len(discrepancies),
                height_disagreement_mm=summary(discrepancies))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",nargs="?",type=Path)
    path = parser.parse_args().file
    if path is None:
        path = max(Path("runs/visibility/tracks").glob("*.json"),default=None)
    if path is None:
        parser.error("Save a camera track in the monitor first")
    print(path)
    print(json.dumps(report(json.loads(path.read_text(encoding="utf8"))),indent=2))
