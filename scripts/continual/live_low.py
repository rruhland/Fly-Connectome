"""CL276. Public anticipation in continuous camera games."""
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import arrival_games as run,recall_motor as motor,shared_stroke as low
from .arrival_games import digest,_read,_write

ROOT = Path('artifacts/cl276_live_low')
PLAN = ROOT/'PROTOCOL.md'
BANK = ROOT/'strokes.json'
GROUPS = ((0,0),(0,2),(0,3),(1,0))
ROLE = 'frozen'


def export():
    from . import shared_trials as trial
    from scripts.experimental import tt1065_rotary_transfer as kine
    files = {Path(trial.__file__),Path(kine.__file__),Path(trial.drive.T.__file__),kine.MODEL,
             Path(trial.stand.__file__),trial.ROOT/'results.json',PLAN}
    assert _read(trial.ROOT/'results.json')['outcomes']['conservative']['passed']
    arm = kine.Arm()
    arm.coef[:3,0] += trial.stand.DELTA
    b = trial.export(arm,files)
    _write(BANK,dict(strokes={k:[q.tolist(),v.tolist(),d] for k,(q,v,d) in b.items()},
                     pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def exemplar(panel):
    q,v,d = _read(BANK)['strokes']['12658' if panel==0 else '15328']
    return np.array(q),np.array(v),d


class Session(run.Session):
    def __init__(self,panel,slot,role):
        super().__init__(panel,0,role)
        self.exemplar = exemplar(panel)
        self.low = False

    def motion(self,F,tick,limits,bank,amount):
        if self.check is None and self.low:
            assert not amount and self.earned and 1<=self.used<=14
            u,_ = low.motion(self.exemplar,tick['x'],tick['ref'],np.asarray(limits))
            self.tapes.append(u)
            self.game[-1].append(len(self.tapes))
            self.low = False
            self.tape = None
            return u.copy()
        return super().motion(F,tick,limits,bank,amount)


class Preparation:
    def __init__(self,agent,role):
        self.a = agent
        self.a.reset()
        self.a.low = False
        self.earned = agent.earned
        self.seen = False
        self.last = self.first = self.goal = None

    def command(self,x,ref,limits):
        a = self.a
        if not a.paid:
            self.last = x
            return
        if not self.seen:
            self.seen = True
            if low.begin(self.earned,a.paid,self.last) and self.last[3]<0:
                self.goal = low.windup(ref,limits)
        if self.goal is not None and self.first is None and x is not None and x[4]<-.85:
            self.first = x
        if a.tape is None and run.credit_cue.eligible('credit',x,a.paid):
            if low.accept(self.first):
                a.low = True
                a.tape = low.prepare(a.exemplar,ref,limits,14)
            else:
                a.tape,_,_ = a.learner.choose(x,a.q,ref)
        if a.tape is not None:
            cmd = a.tape[a.used]
            a.used += 1
            return np.r_[cmd,0.]
        if self.goal is not None:
            return np.r_[np.clip((self.goal-ref[:5])/limits[0,:5],-.8,.8),0.]


def protocol(slot,role):
    plan = run.build(slot,role)
    files = {PLAN,BANK,motor.BANK,Path(__file__)}
    files.update(Path(x.__file__) for x in (run,run.job,run.credit_cue,motor,motor.prior,low,low.path,low.cam))
    plan['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    plan['gate'] = 'CL276 early low stroke on CL242 development starts'
    return plan


def worker(panel,slot,core):
    os.sched_setaffinity(0,{core})
    with patch.multiple(run,ROOT=ROOT,PLAN=PLAN,ROLES=(ROLE,),Session=Session,Preparation=Preparation,
                        protocol=protocol,motor=motor):
        run.worker(panel,slot,ROLE,False,core)


def batch():
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1188_switch_witness,tt2260_low_after_high
    assert len(os.listdir('/proc/self/task'))==1
    assert all(digest(k)==v for k,v in _read(BANK)['pins'].items())
    cores = sorted(os.sched_getaffinity(0))
    tasks = [(p,s,c) for (p,s),c in zip(GROUPS,cores)
             if not (ROOT/f'panel-{p}/case-{s}/{ROLE}/direct/observer.npz').exists()]
    if tasks:
        with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            pool.starmap(worker,tasks,chunksize=1)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    export() if sys.argv[1:] else batch()
