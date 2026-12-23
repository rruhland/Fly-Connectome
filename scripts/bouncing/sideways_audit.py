"""Check matched histories and measure lateral errors after simulated impacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .plate_score import RELEASE
from .residual_score import divergence
from .unwind_audit import report


def verify(row):
    """All comparison roles should start changing targets only after the same cue."""
    prior = row["prior"]
    cue = prior["shadow"]
    ms = None if cue is None else round(1000*(cue["time"]-RELEASE))
    for k in ("relative","neutral","inverted"):
        candidate = row[k]
        if any(prior[key]!=candidate[key] for key in ("lead","carried","weight","at")):
            raise ValueError("Mismatched starting history")
        first = divergence(candidate,prior)
        if first is not None and (ms is None or first<ms):
            raise ValueError("Target difference before roll decision")
        if candidate["steer"]!=candidate["shadow"]:
            raise ValueError("Post-hold replay differs")
        other = candidate["shadow"]
        if cue is None and other is None:
            continue
        if cue is None or other is None or any(cue[j]!=other[j] for j in cue if j!="correction"):
            raise ValueError("Different evidence before roll decision")
        factor = {"relative":1,"neutral":0,"inverted":-1}[k]
        if not np.array_equal(other["correction"],factor*np.asarray(cue["correction"])):
            raise ValueError("Unexpected roll control")
    return ms


def audit(panels):
    rows = [r for p in panels for c in p["cases"].values() for r in c["rows"]]
    timed = [(verify(r),r) for r in rows]
    fired = [(ms,r) for ms,r in timed if ms is not None]
    # Retain the same denominator across roles, including terminal rim misses
    # on the third approach. No missing third approach gets a zero error.
    second = [r for ms,r in fired if all(len(a["hits"])>=2 and ms<a["hits"][1]["ms"]
                                        for a in r.values())]
    third = [r for r in second if all(len(a["impacts"])>=3 for a in r.values())]
    def mean(items):
        return round(float(np.mean(np.abs(items))),2) if items else None
    stats = report(panels)
    for k,v in stats.items():
        v.update(cues=len(fired),before_second=len(second),third_plane=len(third),
                 speed_mm_s=mean([r[k]["impacts"][1]["velocity"][1] for r in second]),
                 sideways_mm=mean([r[k]["impacts"][2]["mm"][1] for r in third]),
                 along_mm=mean([r[k]["impacts"][2]["mm"][0] for r in third]),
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
