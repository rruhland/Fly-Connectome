"""Audit common pre-decision histories and subsequent simulated approaches."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_reach import opening, shift
from .plate_score import RELEASE
from .residual_score import divergence
from .unwind_audit import report


def verify(row):
    prior = row["prior"]
    optical = "shadow" in prior
    cue = prior["shadow"] if optical else row["relative"]["steer"]
    ms = None if cue is None else round(1000*(cue["time"]-RELEASE))
    for k,candidate in row.items():
        if "encoder" in prior and candidate["encoder"]!=cue:
            raise ValueError("Encoder replay disagrees")
        if k=="prior":
            continue
        if any(candidate[j]!=prior[j] for j in ("lead","carried","weight","at")):
            raise ValueError("Unmatched history or observation")
        if candidate["steer"]!=cue or (optical and candidate["shadow"]!=cue):
            raise ValueError("Cue replay disagrees")
        expected = np.zeros(3)
        if cue is not None:
            expected = shift(cue["correction"][1],k) if optical else opening(cue["travel"],k)
        if not np.array_equal(candidate["bias"],expected):
            raise ValueError("Incorrect pitch origin")
        first = divergence(candidate,prior)
        if first is not None and (ms is None or first<ms):
            raise ValueError("Command changed before evidence")
    return ms


def audit(panels):
    rows = [r for p in panels for c in p["cases"].values() for r in c["rows"]]
    timed = [(verify(r),r) for r in rows]
    fired = [(ms,r) for ms,r in timed if ms is not None]
    second = [r for ms,r in fired if all(len(a["hits"])>=2 and ms<a["hits"][1]["ms"]
                                        for a in r.values())]
    third = [r for r in second if all(len(a["impacts"])>=3 for a in r.values())]

    def mean(items):
        return round(float(np.mean(np.abs(items))),2) if items else None

    stats = report(panels)
    for k,v in stats.items():
        v.update(cues=len(fired),before_second=len(second),third_plane=len(third),
                 pitch_deg=mean([r[k]["impacts"][1]["angle"][0] for r in second]),
                 along_mm_s=mean([r[k]["impacts"][1]["velocity"][0] for r in second]),
                 up_second=sum(r[k]["hits"][1]["speed"]>.01 for r in second),
                 along_mm=mean([r[k]["impacts"][2]["mm"][0] for r in third]),
                 across_mm=mean([r[k]["impacts"][2]["mm"][1] for r in third]),
                 third_miss=sum(len(r[k]["hits"])==2 for r in third),
                 early_change=sum(bool(r[k]["hits"]) and first is not None and
                                  first<r[k]["hits"][0]["ms"] for r in rows
                                  for first in [divergence(r[k],r["prior"])]))
    return stats


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    a = cli.parse_args()
    print(json.dumps(audit([json.loads(p.read_bytes()) for p in a.paths]),allow_nan=False,indent=2))
