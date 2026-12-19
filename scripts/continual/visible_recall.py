"""CL622. A second, disjoint set of three lessons with no encoder mask."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import joint_recall as job
from .joint_recall import cuts,test,worker,digest

ROOT = Path('artifacts/cl622_visible_recall')
PREVIOUS = job.ROOT/'results.json'


def cases(slot,files):
    files.update((Path(__file__),PREVIOUS))
    prior = worker._read(PREVIOUS)
    earlier = {r['id'] for r in prior['lessons']}
    openings = [item for item in cuts.cases(slot,files) if item[3]==0]
    assert len(openings)==6
    for i,item in enumerate(openings[3:]):
        assert item[1]['card']['id'] not in earlier
        yield True,i,item
    i = 0
    for item in test.cases(slot,files):
        if item[3]>0:
            yield False,i,item
            i += 1
    assert i in (47,51,26,16)


@contextmanager
def context():
    with patch.multiple(job,ROOT=ROOT,cases=cases,K=6,MASK=0):
        yield


if __name__=='__main__':
    with context():
        job.run(int(sys.argv[1]))
