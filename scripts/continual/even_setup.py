"""CL1123. Reduce changes of reference velocity during the two empty observations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import centered_setup as previous
from .centered_setup import play,source,prior,desk,ROLES

ROOT = Path('artifacts/cl1123_even_setup')
STEP = 360/4096


def path(g):
    return ROOT/f'part-{g}.json.gz'


def segment(a,b,n):
    delta = np.array(b)-a
    if np.any(abs(delta)>2*n):
        raise ValueError('Outside calibration rate limit')
    out = np.zeros((n,len(a)),dtype=int)
    for j,d in enumerate(delta):
        for level in range(2):
            count = max(0,min(n,abs(int(d))-level*n))
            start = (n-count)//2
            out[start:start+count,j] += int(np.sign(d))
    return a+out.cumsum(axis=0)


def calibration():
    original,stops = previous.calibration()
    counts = np.rint(original/STEP).astype(int)
    for start,end in zip(stops,stops[1:]):
        finish = end-15
        counts[start:finish] = segment(counts[start-1],counts[end-1],finish-start)
    return counts*STEP,stops


@contextmanager
def setup():
    with (desk.setup(),patch.object(source.base,'calibration',calibration),patch.object(play,'ROOT',ROOT)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
