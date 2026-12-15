"""CL134. Reuse all three CL133 arms unchanged on another measured release roster."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch
from . import high_deck as deck,live_high_score as pilot
from .high_deck import ROOT,PLAN,_read,_write,digest
from .live_high_score import job,trace,before,old,ROLES

ALL = ('stock',*ROLES)


@contextmanager
def context():
    with (patch.multiple(job,ROOT=ROOT,PLAN=PLAN,deck=deck),
          patch.multiple(job.stock,ROOT=ROOT,PLAN=PLAN,deck=deck)):
        yield


def run(slot,role):
    with context():
        if role=='stock':
            job.stock.run(slot,role)
        else:
            job.run(slot,role)


def replay(slot,role):
    with context():
        trace.run(slot,role)


def batch(action):
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history,tt1188_switch_witness
    assert action in ('play','replay')
    assert len(os.listdir('/proc/self/task'))==1
    with context():
        def need(i,k):
            root = job.folder(i,k)
            if action=='replay':
                return not (root.parent/'prepared.json').exists()
            return not (root/('fixed.json' if k=='stock' else 'choices.json')).exists()
        jobs = [(i,k) for k in (ALL if action=='play' else ROLES) for i in range(4) if need(i,k)]
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run if action=='play' else replay,jobs,chunksize=1)


if __name__=='__main__':
    batch(sys.argv[1])
