"""CL230. Complete the paired first and second path outcomes on the CL225 stream."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import previous_ball as job
from .previous_ball import digest,_read,_write

ROOT = Path('artifacts/cl230_delayed_credit')
PLAN = ROOT/'PROTOCOL.md'
original = job.assign


def assign(z):
    existing = {r['row'] for r in original(z) if r['alt']==1}
    remaining = [i for i in np.flatnonzero(z['outcome'][:,1,0]) if i not in existing]
    # Spread repeat interventions on game 23 across different four-game blocks.
    assert remaining==[2,19,26,28,49,51,52,53,58,61]
    order = [2,19,26,49,28,51,52,53,58,61,2,49]
    rows = []
    for pos,i in enumerate(order):
        g,j,k = map(int,z['index'][i])
        rows.append(dict(row=i,game=g,point=j,leg=k,alt=int(pos<10)))
    return rows


@contextmanager
def context():
    with patch.multiple(job,ROOT=ROOT,PLAN=PLAN,assign=assign):
        yield


def worker(block,replay):
    with context():
        if replay:
            job.worker(block,True)
            return
        inputs = job.load()
        inputs[-1].add(Path(__file__))
        with job.context(block,inputs):
            job.job.run(block,job.ROLE)


def batch():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1188_switch_witness,tt2260_low_after_high
    assert len(job.os.listdir('/proc/self/task'))==1
    with context(),job.mp.get_context('fork').Pool(3,maxtasksperchild=1) as pool:
        for replay in (False,True):
            tasks = []
            for block in range(3):
                root = job.folder(block)
                file = root.parent/'prepared.json' if replay else root/'choices.json'
                if not file.exists():
                    tasks.append((block,replay))
            if tasks:
                pool.starmap(worker,tasks,chunksize=1)


if __name__=='__main__':
    batch()
