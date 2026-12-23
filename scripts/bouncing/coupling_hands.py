"""Matched hand motion tests for the guarded and local motion checks."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_coupling import Coupling
from .aim_hands import CARRIED, DROPS, run
from .grip_pixels import hands

METHODS = ("extended","relative","strict","confirm","contour")


def trials(ref,timing):
    return dict(guarded=Boundary(ref,timing,"guarded"),
                **{k:Coupling(ref,timing,k) for k in METHODS})


def score(first,count,case,patches,bg,roll):
    rows = [run(i,case,patches,bg,comparison=trials,roll=roll) for i in range(first,first+count)]
    samples = [r for r in rows if r is not None]
    for k in ("guarded",*METHODS):
        found = [r[k] for r in samples if k in r]
        common = [r[k]-r["guarded"] for r in samples if k in r and "guarded" in r]
        yield dict(case=case,method=k,n=count,acquired=len(samples),started=len(found),
                   added=sum(k in r and "guarded" not in r for r in samples),
                   lost=sum(k not in r and "guarded" in r for r in samples),
                   later=sum(v>0 for v in common),premature=sum(t<0 for t in found))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first",type=int,required=True)
    cli.add_argument("--count",type=int,default=32)
    cli.add_argument("--background",type=Path,required=True)
    cli.add_argument("--hands",type=Path)
    cli.add_argument("--roll",type=float,default=13.)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("cases",nargs="+",choices=DROPS+CARRIED)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    patches = hands(a.hands)
    bg = np.ascontiguousarray(np.load(a.background,allow_pickle=False)[0,:,:,::-1])
    rows = [r for case in a.cases for r in score(a.first,a.count,case,patches,bg,a.roll)]
    with a.out.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
