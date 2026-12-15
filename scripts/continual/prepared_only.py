"""CL135. Restrict the alternative motor to strokes already in preparation."""
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch
from . import high_transfer as previous
from .high_transfer import job, trace, digest

ROOT = Path('artifacts/cl135_prepared_only')
PLAN = ROOT/'PROTOCOL.md'
PANELS = ('cl133','cl134')
ROLE = 'central'
ORIGINAL = job.protocol


def protocol(slot,role):
    plan = ORIGINAL(slot,role)
    plan['pins'][str(Path(__file__).relative_to(Path.cwd()))] = digest(__file__)
    plan['gate'] = 'CL135 require active preparation for high motor'
    return plan


class Motor(job.Motor):
    active = False

    def motion(self,F,tick,limits,bank,amount):
        if self.check is None:
            self.earned = self.earned and self.active
            self.active = False
        return super().motion(F,tick,limits,bank,amount)


class Preparation(job.Preparation):
    def command(self,x,ref,limits):
        cmd = super().command(x,ref,limits)
        self.motor.active = cmd is not None
        return cmd


def source(panel):
    assert panel in PANELS
    return previous.context() if panel=='cl134' else nullcontext()


@contextmanager
def context(panel):
    with source(panel), patch.multiple(job, ROOT=ROOT/panel, PLAN=PLAN, Motor=Motor,
                                       Preparation=Preparation, protocol=protocol):
        yield


def worker(panel,slot,action):
    with context(panel):
        if action=='play':
            job.run(slot,ROLE)
        else:
            trace.run(slot,ROLE)


def batch(action):
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history,tt1188_switch_witness
    assert action in ('play','replay') and len(os.listdir('/proc/self/task'))==1
    jobs = []
    for panel in PANELS:
        with context(panel):
            for slot in range(4):
                path = job.folder(slot,ROLE)
                done = path/'choices.json' if action=='play' else path.parent/'prepared.json'
                if not done.exists():
                    jobs.append((panel,slot,action))
    if jobs:
        with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            pool.starmap(worker,jobs,chunksize=1)


if __name__=='__main__':
    batch(sys.argv[1])
