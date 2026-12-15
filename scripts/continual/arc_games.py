"""CL152. Direct optical preparation, then one causal refresh on control six."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import prepared_fresh as prior
from .arc_deck import PLAN,Deck,arc,digest,_read,_write

job = prior.job
ORIGINAL = job.protocol
ROLE = prior.ROLE
PANEL = 0


class Refresh(np.ndarray):
    """Tag the selected stroke to allow its single optical update."""


class Motor:
    def __init__(self):
        from scripts.experimental import tt1730_approach_history as opt
        self.forecast = opt.flight
        self.practiced = set()
        self.earned = False
        self.check = None
        self.game = []

    def motion(self,F,tick,limits,bank,amount):
        assert not amount
        f = self.forecast(tick['x'])
        if self.check is None:
            use = bool(self.earned and arc.active(f))
            self.game[-1].append(use)
        else:
            use = next(self.check)
        if not use:
            return job.BASE(F,tick,limits,bank,amount)
        return arc.follow(f,tick['ref'][:5],np.asarray(limits),True)[0].view(Refresh)


class Preparation:
    def __init__(self,motor,role):
        self.motor = motor
        self.seen = False
        self.goal = None

    def command(self,x,ref,limits):
        if not self.seen and job.early.cue(x):
            self.seen = True
            f = self.motor.forecast(x)
            if arc.active(f):
                q,v,_,_ = arc.target(f)
                self.goal = np.clip(q-6*v,*limits[1:,:5])
        if self.goal is not None:
            return np.r_[np.clip((self.goal-ref[:5])/limits[0,:5],-.8,.8),0.]


def protocol(slot,role):
    p = ORIGINAL(slot,role)
    for f in (Path(__file__),Path(arc.__file__),Path(arc.tracking.__file__),arc.ROOT/'results.json'):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    p.update(gate='CL152 TT2051 plus prepared arc and sixth-control refresh')
    return p


@contextmanager
def context():
    from scripts.experimental import tt2280_fresh_switch as task,tt1730_approach_history as opt
    L = task.F.L
    class Select(L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if j==6 and isinstance(getattr(self,'motion',None),Refresh) and x is not None and x[4]<-.85:
                update,_ = arc.follow(opt.flight(x),ref[:5],np.asarray(limits),True)
                self.motion[6:] = update[:26]
            return super().step(j,x,q,prev,ref,limits)
    deck = Deck(PANEL)
    settings = dict(ROOT=deck.root,PLAN=PLAN,deck=deck)
    with (patch.multiple(job.stock,**settings),patch.object(L,'Select',Select),
          patch.multiple(job,**settings,Motor=Motor,Preparation=Preparation,protocol=protocol)):
        yield


def batch(k):
    global PANEL
    PANEL = k
    assert Deck(k).DECK.exists()
    with patch.object(prior,'context',context):
        prior.batch('play')
        prior.batch('replay')


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    batch(int(sys.argv[1]))
