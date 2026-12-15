"""CL255. Fresh matched direct players with a streaming opening gate."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import multiprocessing as mp
import os
import sys
import numpy as np
from . import arrival_games as run,arrival_audit as witness,serve_stream as stream
from .serve_deck import Deck,ROOT,PLAN,_read,_write,digest
from .serve_stream import motor

ROLES = ('stock','nearest')
original_context = run.context


class Session(run.Session):
    def __init__(self,panel,slot,role):
        # Both observers are frozen. There is no ordered dependency between slots.
        super().__init__(panel,0,role)
        self.gate = stream.Gate(role=='nearest')
        self.openings = []

    def motion(self,F,tick,limits,bank,amount):
        assert not amount
        if self.check is not None:
            code = next(self.check)
            if code<0:
                return self.openings[-code-1].copy()
            if code:
                return self.tapes[code-1].copy()
            return run.job.BASE(F,tick,limits,bank,amount)
        if not self.earned:
            initial = self.gate.onset()
            if initial is not None:
                self.openings.append(initial)
                self.game[-1].append(-len(self.openings))
                return initial.copy()
        return super().motion(F,tick,limits,bank,amount)


def protocol(slot,role):
    plan = run.build(slot,role)
    files = {Deck(0).DECK,PLAN,motor.BANK,stream.BANK,stream.ROOT/'results.json'}
    files.update(Path(x.__file__) for x in (run,run.job,run.credit_cue,stream,stream.risk,motor,motor.prior,
                                           motor.path,motor.cam))
    files.add(Path(__file__))
    plan['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    plan['gate'] = 'CL255 paired serve pilot. Frozen motor and nearest historical failure.'
    return plan


@contextmanager
def context(panel,role,agent=None):
    from scripts.experimental import tt2280_fresh_switch as task
    L = task.F.L.G.L
    with original_context(panel,role,agent):
        class Player(L.Player):
            def command(self,x,q,ref,stride,lo,hi):
                if not self.tick:
                    agent.gate.reset()
                    self.opening_packets = []
                u = super().command(x,q,ref,stride,lo,hi)
                if not self.windows:
                    self.opening_packets.append(None if x is None else x.tolist())
                    v = agent.gate.command(x,q,ref)
                    if v is not None:
                        return v
                elif len(self.windows)==1 and 'opening_packets' not in self.windows[0]:
                    self.windows[0]['opening_packets'] = self.opening_packets
                return u
        with patch.object(L,'Player',Player):
            yield


@contextmanager
def setup():
    with patch.multiple(run,ROOT=ROOT,PLAN=PLAN,Deck=Deck,ROLES=ROLES,Session=Session,context=context,
                        protocol=protocol,motor=motor),patch.multiple(witness,ROOT=ROOT,motor=motor):
        yield


def worker(slot,role,check,core):
    os.sched_setaffinity(0,{core})
    with setup():
        run.worker(0,slot,role,check,core)


def batch(n):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1188_switch_witness,tt2260_low_after_high
    assert len(os.listdir('/proc/self/task'))==1
    assert n in (1,4)
    proof = _read(Deck.DECK)
    assert all(digest(k)==v for k,v in proof['pins'].items())
    if n>1:
        pilot = _read(ROOT/'pilot.json')
        assert pilot['repeat'] and all(digest(k)==v for k,v in pilot['pins'].items())
    cores = sorted(os.sched_getaffinity(0))
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool,setup():
        for check in (False,True):
            tasks = []
            for slot in range(n):
                for j,role in enumerate(ROLES):
                    folder = run.folder(0,slot,role)
                    target = (folder.parent/'prepared.json') if check else folder/'observer.npz'
                    if not target.exists():
                        tasks.append((slot,role,check,cores[(slot*2+j)%len(cores)]))
            if tasks:
                pool.starmap(worker,tasks,chunksize=1)


if __name__=='__main__':
    batch(int(sys.argv[1]))
