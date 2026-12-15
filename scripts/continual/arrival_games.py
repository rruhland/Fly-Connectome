"""CL225. Earned first-cue reference paths and a single observer across starts."""
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import arrival_motor as motor, pan_games as baseline,credit_cue
from .pan_games import job, Deck, arc_live
from .pan_deck import digest,_read,_write

ROOT = motor.ROOT
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('frozen','online')
trace = arc_live.prior.trace
build = job.protocol


def folder(panel,slot,role):
    return ROOT/f'panel-{panel}'/f'case-{slot}'/role/'direct'


def prior(panel,slot,role):
    return folder(panel,slot-1,role)/'observer.npz' if slot else motor.BANK


def protocol(slot,role):
    result = build(slot,role)
    files = [Path(__file__),PLAN,motor.BANK,ROOT/'export.json',prior(job.deck.k,slot,role)]
    files.extend(Path(m.__file__) for m in (motor,motor.cam,motor.path,credit_cue))
    result['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    result.update(gate='CL225 early optical response on CL163 development launches')
    return result


class Session:
    def __init__(self,panel,slot,role):
        self.game = []
        self.check = None
        self.tapes = []
        self.learner = motor.Motor(role=='online')
        if slot:
            with np.load(prior(panel,slot,role)) as z:
                m = self.learner.observer
                m.coef[:] = z['coef']
                m.cov[:] = z['cov']
                m.n = int(z['n'])
        self.start = self.learner.observer.n
        self.reset()

    def reset(self):
        self.learner.pending = None
        self.tape = None
        self.paid = False
        self.q = None
        self.used = 0

    def motion(self,F,tick,limits,bank,amount):
        assert not amount
        if self.check is None:
            code = 0
            if self.tape is not None:
                assert self.earned and self.used<=14
                self.tapes.append(self.tape[self.used:self.used+32])
                code = len(self.tapes)
                self.tape = None
            self.game[-1].append(code)
        else:
            code = next(self.check)
        if code:
            return self.tapes[code-1].copy()
        return job.BASE(F,tick,limits,bank,amount)


class Preparation:
    def __init__(self,agent,role):
        self.agent = agent
        agent.reset()

    def command(self,x,ref,limits):
        a = self.agent
        if a.tape is None and credit_cue.eligible('credit',x,a.paid):
            np.testing.assert_allclose(limits,a.learner.limits,rtol=0.,atol=1.e-12)
            a.tape,_,_ = a.learner.choose(x,a.q,ref)
        if a.tape is not None:
            cmd = a.tape[a.used]
            a.used += 1
            return np.r_[cmd,0.]


@contextmanager
def context(panel,role,agent=None):
    from scripts.experimental import tt2280_fresh_switch as task
    L = task.F.L.G.L
    class Player(L.Player):
        def command(self,x,q,ref,stride,lo,hi):
            if not self.tick:
                agent.reset()
            agent.q = q[:5].copy()
            agent.paid = bool(self.updates and len(self.updates)==len(self.windows) and self.updates[-1]['legal'])
            agent.learner.observe(x)
            return super().command(x,q,ref,stride,lo,hi)
    deck = Deck(panel)
    with (patch.object(L,'Player',Player),
          patch.multiple(job,ROOT=ROOT/f'panel-{panel}',PLAN=PLAN,deck=deck,ROLES=ROLES,
                         Motor=lambda:agent,Preparation=Preparation,protocol=protocol),
          patch.multiple(job.stock,ROOT=deck.root,PLAN=PLAN,deck=deck)):
        yield


def worker(panel,slot,role,replay,core):
    root = folder(panel,slot,role)
    if replay:
        os.sched_setaffinity(0,{core})
        with patch.object(trace.replay.rd,'ROOT',root.parent):
            trace.replay.capture('prepared')
        return
    agent = Session(panel,slot,role)
    with context(panel,role,agent):
        job.run(slot,role)
    obs = agent.learner.observer
    np.savez_compressed(root/'observer.npz',coef=obs.coef,cov=obs.cov,n=obs.n,before=agent.start)
    print(panel,role,slot,agent.start,obs.n,_read(root/'fixed.json')['stats']['scores'],flush=True)


def batch(panel,slots=4):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1188_switch_witness,tt2260_low_after_high
    assert len(os.listdir('/proc/self/task'))==1
    if panel:
        check = _read(ROOT/'panel-0/results.json')
        assert check['repeat'] and all(digest(k)==v for k,v in check['pins'].items())
    assert all(digest(k)==v for k,v in _read(ROOT/'export.json')['pins'].items())
    cores = sorted(os.sched_getaffinity(0))
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        for slot in range(slots+1):
            tasks = []
            for is_replay in (False,True):
                part = slot-int(is_replay)
                if not 0<=part<slots:
                    continue
                for j,role in enumerate(ROLES):
                    root = folder(panel,part,role)
                    target = (root.parent/'prepared.json') if is_replay else (root/'observer.npz')
                    if not target.exists():
                        core = cores[(part+j+2*int(is_replay))%len(cores)]
                        tasks.append((panel,part,role,is_replay,core))
            if tasks:
                pool.starmap(worker,tasks,chunksize=1)


if __name__=='__main__':
    batch(*map(int,sys.argv[1:]))
