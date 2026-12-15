"""CL133. Reissue every new game from the stored native command stream."""
import os
import sys
from unittest.mock import patch
from . import live_high as job,ready_trace as replay


def run(slot,role):
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    with patch.object(replay.rd,'ROOT',job.folder(slot,role).parent):
        replay.capture('prepared')


if __name__=='__main__':
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness,tt2260_low_after_high
    jobs = [(i,k) for k in job.ROLES for i in range(4)
           if not (job.folder(i,k).parent/'prepared.json').exists()]
    assert len(os.listdir('/proc/self/task'))==1
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run,jobs,chunksize=1)
