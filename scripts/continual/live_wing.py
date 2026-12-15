"""CL064. Continuous reference games with a fixed, deck-disjoint movement library."""
from itertools import chain
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import live_stand as live, wing_drive as w
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl064_live_wing')
PLAN = ROOT/'PROTOCOL.md'
SOURCE = ROOT.parent/'tt2290_live_relative/relative/online/protocol.json'
ROLES = ('original','nearest')


def library(flight):
    info = _read(w.ROOT/'checks.json')
    assert all(digest(k)==v for k,v in info['pins'].items())
    center = info['center']
    with np.load(w.base.DATA) as d:
        forecasts = np.stack([flight(x) for x in d['onset']])
    training = w.medoids([w.transfer.memory.DATA,w.transfer.DATA],forecasts,center)
    skip = set(map(int,_read(SOURCE)['deck']['fingerprints']))
    rows = _read(w.base.ROOT/'cases.json')['rows']
    ids = [i for i in sorted(training) if rows[i]['launch'] not in skip]
    return dict(center=center,keys=np.stack([w.key(forecasts[i]) for i in ids]),
                targets=np.stack([training[i] for i in ids]),ids=ids)


def stroke(f,ref,limits,bank):
    k = int(np.argmin(np.sum((bank['keys']-w.key(f))**2,axis=1)))
    z = w.reflect(bank['targets'][k],f,bank['center'])
    t = float(np.clip(z[10]+60*f[2],3.,31.))
    rate = np.clip(z[5:10],-.069,.069)
    return w.transfer.t.motion(ref,np.asarray(limits),z[:5],t,rate,np.zeros((1,5)))[0]


def play(role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task,tt1730_approach_history as opt
    assert role in ROLES
    F = task.F
    folder = ROOT/role/'direct'
    folder.mkdir(exist_ok=True,parents=True)
    plan = folder/'protocol.json'
    bank = library(opt.flight)
    p = _read(SOURCE)
    files = [PLAN,SOURCE,w.ROOT/'checks.json',Path(__file__),Path(w.__file__),Path(live.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(mode='direct',fixture_role=role,reach_verified_for_stand=False,teachers=bank['ids'],
             method=str(PLAN),gate='CL064 historical comparison only.')
    if plan.exists():
        assert _read(plan)==p
    else:
        _write(plan,p)

    class Every(F.L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if not j:
                if self.m.recheck is None:
                    earned = self.m.has_return
                    self.m.has_return = True
                else:
                    it = self.m.prior_returns
                    earned = next(it)
                    self.m.prior_returns = chain([True],it)
            u = super().step(j,x,q,prev,ref,limits)
            if not j and role=='nearest' and earned and x is not None:
                f = opt.flight(x)
                if w.trigger(f):
                    assert self.program==1
                    self.motion = stroke(f,ref,limits,bank)
                    u = np.r_[self.motion[0],0.]
            return u

    with task.J.study(ROOT/role),patch.object(F.L,'Select',Every),live.arena_context():
        F.play('direct',ROLES.index(role))


if __name__=='__main__':
    play(sys.argv[1])
