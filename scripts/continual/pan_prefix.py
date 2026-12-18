"""CL559. Reconstruct the earlier camera packet before intervention."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import rolling_cuts as cuts

ROOT = Path('artifacts/cl559_pan_lead')
LEAD = 4


def points(slot,files):
    files.add(Path(__file__))
    with patch.object(cuts,'LEAD',LEAD):
        for i,p,save in cuts.points(slot,files):
            yield i,p,{t:(j,r) for t,(j,r) in save.items() if t+LEAD==r['tick']}


def context():
    return patch.multiple(cuts.recorder,points=points,ROOT=ROOT)


def cases(slot,files):
    with context():
        yield from cuts.recorder.cases(slot,files)


if __name__=='__main__':
    with context():
        cuts.recorder.capture(int(sys.argv[1]))
