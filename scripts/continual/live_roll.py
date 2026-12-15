"""CL075. Carry one measured wrist correction through complete native games."""
from itertools import chain
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import roll_deck as deck, return_roll as old
from .roll_deck import PLAN,ROOT,_read,_write,digest,live_stand as stand

ROLES = ('stay','after_miss','sign')
PRIOR = old.observer.ROOT/'results.json'
SOURCE = deck.live_wing.SOURCE


def correction(slot,role):
    assert role in ROLES
    before = _read(PRIOR)
    assert all(digest(k)==h for k,h in before['pins'].items())
    return float(old.offsets(before['groups'],slot)[ROLES.index(role)])


def motion(F,tick,limits,bank,amount):
    q,eta = F.Q.K.predict(tick['x'],bank)
    v = F.W.M.key(tick,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = F.Q.L.infer(v,model)[0]
    return F.Q.T.motion(tick['ref'],np.asarray(limits),q-amount*np.eye(5)[4],eta,z)[0]


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def protocol(slot,role):
    reserve = _read(deck.DECK)
    assert all(digest(k)==h for k,h in reserve['pins'].items())
    deck.validate(reserve['deck'])
    p = _read(SOURCE)
    files = [PLAN,SOURCE,deck.DECK,PRIOR,Path(__file__)]
    files += [Path(o.__file__) for o in (deck,stand,old,old.observer.job,old.base)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(mode='direct',fixture_role=role,reach_verified_for_stand=False,case=slot,
             deck=deck.split(reserve['deck'],slot),seed=deck.SEED,allocator_files=reserve['allocator_files'],
             source=str(deck.DECK),method=str(PLAN),gate='CL075 transfer pilot only.')
    return p


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    F = task.F
    G = F.L.G.L.H.G
    root = folder(slot,role)
    root.mkdir(exist_ok=True,parents=True)
    plan = root/'protocol.json'
    p = protocol(slot,role)
    if plan.exists():
        assert _read(plan)==p
    else:
        _write(plan,p)
    amount = correction(slot,role)

    class Every(F.L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if not j:
                if self.m.recheck is None:
                    self.m.has_return = True
                else:
                    it = self.m.prior_returns
                    next(it)
                    self.m.prior_returns = chain([True],it)
            return super().step(j,x,q,prev,ref,limits)

    def gesture(tick,limits,bank,k):
        assert k==1
        return motion(F,tick,limits,bank,amount)

    worker = G.S.C.worker
    cores = sorted(os.sched_getaffinity(0))
    core = cores[slot%len(cores)]
    def setup(_):
        worker([core])
        os.sched_setaffinity(0,{core})
        a = G.S.M.WORLD[0][0]
        geometry = stand.describe(a)
        assert geometry['support']==['cl026_support']
        angle = old.observer.job.ANGLES[slot]
        settings = old.base.check(a.model,angle/.06)
        _write(root/'geometry.json',dict(geometry=geometry,settings=settings,offset=amount))

    with (task.J.study(root.parent),patch.object(G.S.C,'worker',setup),
          patch.object(F.L.G.L,'N',deck.N),patch.object(F.L,'Select',Every),
          patch.object(F,'gesture',gesture),old.observer.job.scene(slot),stand.arena_context()):
        F.play('direct',core)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
