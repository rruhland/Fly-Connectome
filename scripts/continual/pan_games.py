"""CL163. Use only the public credit state, camera and body in live TT2260."""
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import arc_games as arc_live,credit_cue,pan_drive as pan,drive_trials as stroke,gap_forecast
from .arc_games import job,arc
from .pan_deck import Deck,BANK,PLAN,digest

ROLES = ('stock','pan')


def acquire():
    p = gap_forecast.Player()
    with np.load(BANK) as bank:
        for e,f,g in zip(bank['estimate'],bank['onset'],bank['gap'],strict=True):
            p.learn(e,f,None,g,0)
    return p


class Sweep(np.ndarray):
    """The selected stroke can be refreshed once."""


class Motor(arc_live.Motor):
    enabled = False

    def __init__(self):
        super().__init__()
        self.player = acquire()
        with np.load(BANK) as f:
            self.practiced = set(f['launch'])

    def motion(self,F,tick,limits,bank,amount):
        assert not amount
        f = self.forecast(tick['x'])
        if self.check is None:
            use = 0
            if self.earned:
                use = int(arc.active(f))
                if self.enabled and pan.use(f,self.player.late.predict(f,None)):
                    use = 2
            self.game[-1].append(use)
        else:
            use = next(self.check)
        ref = tick['ref'][:5]
        if use==2:
            return stroke.motion(pan,f,np.asarray(limits),'pan',ref)[0].view(Sweep)
        if use==1:
            return arc.follow(f,ref,np.asarray(limits),True)[0].view(arc_live.Refresh)
        return job.BASE(F,tick,limits,bank,amount)


class Preparation(arc_live.Preparation):
    paid = False

    def command(self,x,ref,limits):
        if not self.seen and credit_cue.eligible('credit',x,self.paid):
            self.seen = True
            f = self.motor.forecast(x)
            est = self.motor.forecast(job.early.project(x))
            if self.motor.enabled and pan.use(est,self.motor.player.early.predict(est,None)):
                self.goal = stroke.targets(pan,est,limits,'pan')[0](-6.)
            elif arc.active(f):
                q,v,_,_ = arc.target(f)
                self.goal = np.clip(q-6*v,*limits[1:,:5])
        if self.goal is not None:
            return np.r_[np.clip((self.goal-ref[:5])/limits[0,:5],-.8,.8),0.]


def protocol(slot,role):
    p = arc_live.protocol(slot,role)
    files = [Path(__file__),BANK]+[Path(o.__file__) for o in (credit_cue,stroke,pan,gap_forecast)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(gate='CL163 paid CL151 reference plus optical gap pan only for pan role')
    return p


@contextmanager
def context(panel,role):
    from scripts.experimental import tt2280_fresh_switch as task,tt1730_approach_history as opt
    L = task.F.L
    class PublicCredit(L.G.L.Player):
        def command(self,*args,**kwargs):
            u = super().command(*args,**kwargs)
            Preparation.paid = bool(self.updates and len(self.updates)==len(self.windows)
                                    and self.updates[-1]['legal'])
            return u
    class Select(L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if j==6 and x is not None and x[4]<-.85:
                a = getattr(self,'motion',None)
                if isinstance(a,Sweep):
                    a[6:] = stroke.motion(pan,opt.flight(x),np.asarray(limits),'pan',ref[:5])[0][:26]
                elif isinstance(a,arc_live.Refresh):
                    a[6:] = arc.follow(opt.flight(x),ref[:5],np.asarray(limits),True)[0][:26]
            return super().step(j,x,q,prev,ref,limits)
    deck = Deck(panel)
    cfg = dict(ROOT=deck.root,PLAN=PLAN,deck=deck)
    with (patch.multiple(job.stock,**cfg),patch.object(L,'Select',Select),
          patch.object(L.G.L,'Player',PublicCredit),patch.object(Motor,'enabled',role=='pan'),
          patch.multiple(job,**cfg,Motor=Motor,Preparation=Preparation,ROLES=ROLES,protocol=protocol)):
        yield


def worker(panel,slot,role,replay):
    with context(panel,role):
        if replay:
            arc_live.prior.trace.run(slot,role)
        else:
            job.run(slot,role)


def batch(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch,tt2054_live_policy,tt1730_approach_history,tt1188_switch_witness
    assert len(os.listdir('/proc/self/task'))==1 and Deck(panel).DECK.exists()
    for replay in (False,True):
        jobs = []
        for role in ROLES:
            with context(panel,role):
                for slot in range(4):
                    path = job.folder(slot,role)
                    receipt = path.parent/'prepared.json' if replay else path/'choices.json'
                    if not receipt.exists():
                        jobs.append((panel,slot,role,replay))
        if jobs:
            with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
                pool.starmap(worker,jobs,chunksize=1)


if __name__=='__main__':
    batch(int(sys.argv[1]))
