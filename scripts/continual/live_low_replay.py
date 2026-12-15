"""CL276. Reissue all actions without a player and verify the physical event sequence."""
from unittest.mock import patch
import multiprocessing as mp
import os
import sys
from .live_low import run,ROOT,GROUPS,ROLE


def replay(panel,slot,core):
    with patch.object(run,'ROOT',ROOT):
        run.worker(panel,slot,ROLE,True,core)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness,tt2260_low_after_high
    assert len(os.listdir('/proc/self/task'))==1
    tasks = []
    for (p,s),core in zip(GROUPS,sorted(os.sched_getaffinity(0))):
        folder = ROOT/f'panel-{p}/case-{s}/{ROLE}'
        assert (folder/'direct/observer.npz').exists()
        if not (folder/'prepared.json').exists():
            tasks.append((p,s,core))
    if tasks:
        with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            pool.starmap(replay,tasks,chunksize=1)
