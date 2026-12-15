"""CL049. Same learned direct player as CL048 on the original clamp."""
from itertools import chain
from pathlib import Path
import sys
from unittest.mock import patch

from . import live_stand as live

ROOT = Path('artifacts/cl049_crossed_openings')
PLAN = ROOT/'PROTOCOL.md'


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    F = task.F
    folder = ROOT/'direct'
    folder.mkdir(exist_ok=True)
    plan = folder/'protocol.json'
    p = _read(live.SOURCE)
    pins = [PLAN,live.SOURCE,Path(__file__).relative_to(Path.cwd()),Path(live.__file__).relative_to(Path.cwd())]
    p['pins'].update({str(k):_hash(k) for k in pins})
    p.update(mode='direct',fixture_role='clamp_all',method=str(PLAN),gate='See CL049 protocol.')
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

    with task.J.study(ROOT),patch.object(F.L,'Select',Every):
        F.play('direct',0)


if __name__=='__main__':
    run()
