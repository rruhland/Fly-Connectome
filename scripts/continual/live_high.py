"""CL133. Commit to a high drive at ordinary onset, optionally prepare earlier."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import opening as stock,preview as early
from .opening import live,deck,_read,_write,digest
from .preview import face

ROOT = Path('artifacts/cl133_live_high')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('high','central')
BASE = live.base.motion


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def protocol(slot,role):
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    with patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck):
        plan = stock.BUILD(slot,role)
    files = {PLAN,body.MODEL,face.DATA,face.ROOT/'checks.json',Path(__file__)}
    files.update(Path(x.__file__) for x in (stock,early,face,face.w,face.w.transfer.t,early.b.stand,body,opt))
    plan['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    plan.update(gate='CL133 high and central development pilot',handle='stock')
    return plan


def central(f):
    return f[1]>1.10 and abs(f[0])<.20


class Motor:
    def __init__(self):
        from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as optical
        self.forecast = optical.flight
        arm = body.Arm()
        self.center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
        arm.coef[:3,0] += early.b.stand.DELTA
        assert all(digest(k)==v for k,v in _read(face.ROOT/'checks.json')['pins'].items())
        with np.load(face.DATA) as f:
            self.memory = face.encode(arm,f['keys'],f['strokes'])
            self.practiced = set(f['launch'])
        self.check = None
        self.game = []
        self.earned = False

    def value(self,f,limits):
        return face.actions(self.memory,f,self.center,limits)[0][1]

    def motion(self,F,tick,limits,bank,amount):
        assert amount==0.
        f = self.forecast(tick['x'])
        if self.check is None:
            use = bool(self.earned and f[1]>1.04)
            self.game[-1].append(use)
        else:
            use = next(self.check)
        if not use:
            return BASE(F,tick,limits,bank,amount)
        z = self.value(f,np.asarray(limits))
        return face.motion(tick['ref'],np.asarray(limits),z[None])[0]


class Preparation:
    def __init__(self,motor,role):
        self.motor,self.role = motor,role
        self.seen = False
        self.goal = None

    def command(self,x,ref,limits):
        if self.role=='central' and early.cue(x):
            first = not self.seen
            self.seen = True
            if self.goal is not None or (first and central(self.motor.forecast(x))):
                projected = self.motor.forecast(early.project(x))
                if projected[1]>1.04:
                    z = self.motor.value(projected,limits)
                    self.goal = np.clip(z[:5]-6*z[5:10],*limits[1:,:5])
        if self.goal is not None:
            return np.r_[np.clip((self.goal-ref[:5])/limits[0,:5],-.8,.8),0.]


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    L = task.F.L.G.L
    agent = Motor()

    class Fixed(live.Calibration):
        def __init__(self,arm,shift,_):
            super().__init__(arm,shift,'zero')
        def start(self):
            super().start()
            agent.game.append([])

    class Player(L.Player):
        def command(self,x,q,ref,stride,lo,hi):
            agent.earned = bool(self.updates)
            u = super().command(x,q,ref,stride,lo,hi)
            if not self.windows or not self.windows[-1].get('outgoing'):
                return u
            w = self.windows[-1]
            if 'anticipation' not in w:
                self.prep = Preparation(agent,role)
                w['anticipation'] = []
            v = self.prep.command(x,ref,np.asarray([stride,lo,hi]))
            w['anticipation'].append([self.tick-1,None if x is None else x.tolist(),ref[:5].tolist(),v is not None])
            return u if v is None else v

    original = L.verify
    def verify(game,*args,**kwargs):
        agent.check = iter(agent.game[game['index']])
        try:
            result = original(game,*args,**kwargs)
            assert next(agent.check,None) is None
            return result
        finally:
            agent.check = None

    with (patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,protocol=protocol,Calibration=Fixed,ROLES=ROLES),
          patch.object(live.base,'motion',agent.motion),patch.multiple(L,Player=Player,verify=verify),
          patch.object(live.base.old.observer.job,'scene',lambda _:stock.scene('stock')),
          patch.object(live.base.old.base,'check',lambda m,step:stock.geometry(m,'stock'))):
        live.run(slot,role)
    assert len(agent.game)==4
    _write(folder(slot,role)/'choices.json',agent.game)
    print(slot,role,agent.game,flush=True)


def batch():
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history
    assert len(os.listdir('/proc/self/task'))==1
    jobs = [(s,r) for r in ROLES for s in range(4) if not (folder(s,r)/'choices.json').exists()]
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run,jobs,chunksize=1)


if __name__=='__main__':
    batch() if len(sys.argv)==1 else run(int(sys.argv[1]),sys.argv[2])
