"""CL053. Stay in a higher shoulder posture while awaiting the next stroke."""
from itertools import chain
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import live_stand as live

ROOT = Path('artifacts/cl053_ready_shoulder')
PLAN = ROOT/'PROTOCOL.md'
BASE = live.ROOT/'all/direct'
TARGET = -1.05


def command(ref,stride,lo,hi):
    return float(np.clip((np.clip(TARGET,lo,hi)-ref)/stride,-.8,.8))


def play(n):
    start = process_time()
    assert n in (4,12)
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    F = task.F
    L = F.L.G.L
    folder = ROOT/'direct'
    folder.mkdir(exist_ok=True)
    plan = folder/'protocol.json'
    p = _read(BASE/'protocol.json')
    pins = [PLAN,BASE/'protocol.json',BASE/'fixed.json',Path(__file__).relative_to(Path.cwd())]
    p['pins'].update({str(k):_hash(k) for k in pins})
    p.update(method=str(PLAN),gate='CL053 posture comparison only')
    if plan.exists():
        assert _read(plan)==p
    else:
        _write(plan,p)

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

    class Ready(L.Player):
        def command(self,x,q,ref,stride,lo,hi):
            tick = self.tick
            u = super().command(x,q,ref,stride,lo,hi)
            if self.updates and self.active is None:
                assert self.updates[-1]['legal']
                u = u.copy()
                args = [float(v[1]) for v in (ref,stride,lo,hi)]
                u[1] = command(*args)
                self.updates[-1].setdefault('recovery',[]).append([tick,*args])
            return u

    with (task.J.study(ROOT),patch.multiple(L,N=n,Player=Ready),
          patch.object(F.L,'Select',Every),live.arena_context()):
        F.play('direct',1)
    print('including setup',process_time()-start)


if __name__=='__main__':
    play(int(sys.argv[1]))
