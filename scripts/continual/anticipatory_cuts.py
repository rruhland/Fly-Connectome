"""CL430. Capture at the first usable incoming packet, including opening shots."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import earned_cuts as first,random_credit_cuts as second
from .earned_cuts import base,digest,_read,_write

ROOT = Path('artifacts/cl430_anticipatory_path')


def early(obs,t):
    start = max([l for l in range(t+1) if obs[l][0]]+[0])
    for l in range(start,t):
        x = obs[l][1]
        if x is not None and .15<x[1]<=.85 and x[4]<-2.8:
            return l
    return t


def points(slot,files):
    panel,half = divmod(slot,2)
    src = second if panel else first
    files.update(Path(m.__file__) for m in (first,second))
    for k in ([half,half+2] if panel else [half]):
        for i,p,save in src.points(k,files):
            cuts = {}
            for t,(j,r) in save.items():
                l = early(p['obs'],t)
                assert l not in cuts and not np.any(p['actions'][l:t])
                cuts[l] = (j,r)
            yield i,p,cuts


def cases(slot,files):
    with patch.multiple(base,ROOT=ROOT,points=points):
        yield from base.cases(slot,files)


if __name__=='__main__':
    with patch.multiple(base,ROOT=ROOT,points=points):
        base.capture(int(sys.argv[1]))
